from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Annotated, Any, Literal

import napari
import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Signal
import socket
import json
import struct

from sweagent.agent.history_processors import DefaultHistoryProcessor, HistoryProcessor
from sweagent.agent.agents import AbstractAgent, TemplateConfig
from sweagent.agent.models import (
    AbstractModel,
    HumanModel,
    HumanThoughtModel,
    InstanceStats,
    ModelConfig,
    get_model,
)
from sweagent.agent.action_sampler import AbstractActionSampler, ActionSamplerConfig
from sweagent.utils.log import get_logger


# napari_service.py - Fixed version
import napari
import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Signal
import socket
import json
import struct

class NapariService(QObject):
    command_received = Signal(dict)
    
    def __init__(self, port=12345):
        super().__init__()
        self.viewer = None
        self.port = port
        self.server_socket = None
        self.running = True
        self.command_received.connect(self._handle_command)
        
    def start(self):
        """Start napari and network service"""
        self.viewer = napari.Viewer()
        self._start_network_server()
        print(f"Napari service running on port {self.port}")
        return self.viewer
    
    def _start_network_server(self):
        """Start server to listen for external commands"""
        @thread_worker
        def network_server():
            try:
                self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.server_socket.bind(('localhost', self.port))
                self.server_socket.listen(5)
                
                while self.running:
                    try:
                        client_socket, addr = self.server_socket.accept()
                        # Receive complete message
                        message = self._receive_complete_message(client_socket)
                        if message:
                            try:
                                command = json.loads(message)
                                yield command, True  # Success
                            except json.JSONDecodeError as e:
                                print(f"JSON decode error: {e}")
                                yield None, False  # Error
                        
                        client_socket.close()
                        
                    except socket.error as e:
                        if self.running:  # Only log if we're supposed to be running
                            print(f"Socket error: {e}")
                        break
                        
            except Exception as e:
                print(f"Server startup error: {e}")
            finally:
                if self.server_socket:
                    try:
                        self.server_socket.close()
                    except:
                        pass
                        
        worker = network_server()
        worker.yielded.connect(self._process_network_command)
        worker.start()
    
    def _receive_complete_message(self, client_socket):
        """Receive complete message with length prefix"""
        try:
            # First, receive the message length (4 bytes)
            length_data = b''
            while len(length_data) < 4:
                chunk = client_socket.recv(4 - len(length_data))
                if not chunk:
                    return None
                length_data += chunk
            
            message_length = struct.unpack('!I', length_data)[0]
            
            # Now receive the complete message
            message_data = b''
            while len(message_data) < message_length:
                chunk = client_socket.recv(min(4096, message_length - len(message_data)))
                if not chunk:
                    return None
                message_data += chunk
            
            return message_data.decode('utf-8')
            
        except Exception as e:
            print(f"Error receiving message: {e}")
            return None
    
    def _process_network_command(self, data):
        """Process command from network in main thread"""
        command, success = data
        if success and command:
            self.command_received.emit(command)
        
    def _handle_command(self, command):
        """Handle commands in main GUI thread"""
        cmd_type = command.get('type')
        
        try:
            if cmd_type == 'add_image':
                data = np.array(command['data'])
                kwargs = command.get('kwargs', {})
                layer = self.viewer.add_image(data, **kwargs)
                print(f"Added layer: {layer.name}")
                
            elif cmd_type == 'add_points':
                data = np.array(command['data'])
                kwargs = command.get('kwargs', {})
                layer = self.viewer.add_points(data, **kwargs)
                print(f"Added points layer: {layer.name}")
                
            elif cmd_type == 'process_data':
                self._process_data_async(command['data'], command.get('processing_func'))
                
            elif cmd_type == 'close':
                self.stop()
                print("Service closed")
                
        except Exception as e:
            print(f"Error handling command {cmd_type}: {e}")
    
    def _process_data_async(self, data, processing_func_name):
        """Process data in background thread"""
        @thread_worker
        def data_processor():
            try:
                data_array = np.array(data)
                
                if processing_func_name == 'blur':
                    from scipy import ndimage
                    processed = ndimage.gaussian_filter(data_array, sigma=2)
                elif processing_func_name == 'edge':
                    from scipy import ndimage
                    processed = ndimage.sobel(data_array)
                else:
                    processed = data_array
                    
                return processed
            except Exception as e:
                print(f"Processing error: {e}")
                return None
                
        worker = data_processor()
        worker.returned.connect(
            lambda result: self.viewer.add_image(result, name=f'processed_{processing_func_name}') 
            if result is not None else None
        )
        worker.start()
    
    def stop(self):
        """Stop the service"""
        self.running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        # also close the napari viewer
        if self.viewer:
            self.viewer.close()
        print("Napari service stopped")
        
        
class ViewerAgentConfig(BaseModel):
    """This configuration object specifies the behavior of an local agent."""

    name: str = "main"
    templates: TemplateConfig = Field(default_factory=TemplateConfig)
    history_processors: list[HistoryProcessor] = Field(default_factory=lambda: [DefaultHistoryProcessor()])
    model: ModelConfig = Field(description="Model options.")

    max_requeries: int = 3
    """Maximum number of times to requery the model after an error, such as a
    formatting error, a blocked action, or a bash syntax error.
    """
    action_sampler: ActionSamplerConfig | None = None

    type: Literal["local"] = "local"

    # pydantic config
    model_config = ConfigDict(extra="forbid")
    
    napari_port: int = 12345
    """Port for the napari service to run on."""
    
    max_iterations: int = 100


class ViewerAgent(AbstractAgent):
    """An agent that interacts with a viewer application, such as napari."""
    def __init__(
        self,
        *,
        templates: TemplateConfig,
        history_processors: list[HistoryProcessor],
        model: AbstractModel,
        max_requeries: int = 3,
        name: str = "subagent",
        max_trajectory_length: int = 1000,
        napari_port: int = 12345,
        _catch_errors: bool = True,
        _always_require_zero_exit_code: bool = False,
        action_sampler_config: ActionSamplerConfig | None = None,
    ):
        self._catch_errors = _catch_errors
        self._always_require_zero_exit_code = _always_require_zero_exit_code
        self.name = name
        self.model = model
        self.templates = templates
        self.history_processors = history_processors
        
        # this agent does not need to use tools other than the viewer
        self.tools = []
        self.action_sampler = None        
        # Ensure the model is set
        
        self.parse_function = None # todo: write a parse function for this agent, with thoughts and python code execution
        self.history_processors = history_processors
        self.max_requeries = max_requeries
        
        # Set the napari port
        self.napari_port = napari_port
        
        self.logger = get_logger("sub-viewer-agent", emoji="👁️")
        
        # Initialize napari service
        # make this in the background
        self.napari_service = NapariService(port=self.napari_port)
        self.napari_service.start()
        napari.run()
    
    @model_validator(mode="after")
    def validate_config(self):
        """Validate the configuration after initialization."""
        if not isinstance(self.config, ViewerAgentConfig):
            raise ValueError("Invalid configuration type for ViewerAgent")
        if not self.model:
            raise ValueError("Model must be set for ViewerAgent")
        
        # Validate action sampler if provided
        if self.config.action_sampler:
            if not isinstance(self.action_sampler, AbstractActionSampler):
                raise ValueError("Invalid action sampler type for ViewerAgent")
        
        return self
    
    def get_human_model(self) -> HumanModel:
        """Get the human model for this agent."""
        return HumanModel(
            name=self.name,
            thought_model=HumanThoughtModel(
                name=f"{self.name}_thought",
                templates=self.config.templates,
            ),
        )

    def get_instance_stats(self) -> InstanceStats:
        """Get the instance statistics for this agent."""
        return self.instance_stats

    def get_config(self) -> ViewerAgentConfig:
        """Get the configuration for this agent."""
        return self.config

    def get_action_sampler(self) -> AbstractActionSampler | None:
        """Get the action sampler for this agent."""
        return self.action_sampler

    def get_model(self) -> AbstractModel:
        """Get the model used by this agent."""
        return self.model

    def get_name(self) -> str:
        """Get the name of this agent."""
        return self.name

    def get_type(self) -> Literal["local"]:
        """Get the type of this agent."""
        return "local"

    def get_templates(self) -> TemplateConfig:
        """Get the templates used by this agent."""
        return self.config.templates

    def get_history_processors(self) -> list[HistoryProcessor]:
        """Get the history processors used by this agent."""
        return self.config.history_processors

    def get_napari_port(self) -> int:
        """Get the port for the napari service."""
        return self.napari_port 