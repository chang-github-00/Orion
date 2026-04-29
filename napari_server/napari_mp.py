#!/usr/bin/env python3
# napari_service.py - Enhanced version with arbitrary Python command execution
import napari
import numpy as np
from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Signal, QTimer
import socket
import json
import struct
import sys
import traceback
import os
import signal

import sys
from qtpy.QtWidgets import QApplication


class NapariService(QObject):
    # command_received = Signal(dict)
    command_received = Signal(tuple)
    
    def __init__(self, port=12345):
        super().__init__()
        self.viewer = None
        self.port = port
        self.server_socket = None
        self.running = True
        self.viewer_closed = False  # Track if viewer has been closed
        self.command_received.connect(self._handle_command)
        self.cache_path = "/home/user/server/napari_server/.napari_cache/"
        # Set up execution context for arbitrary Python commands
        self.execution_globals = {
            'np': np,
            'napari': napari,
            'viewer': None,  # Will be set when viewer is created
        }
    
    def save_screenshot_viewer(self):
        """Save a screenshot of the current viewer state in a randomly named file"""
        if not self.viewer:
            print("Viewer is not initialized")
            return None
        
        
        filename = f"screenshot_{np.random.randint(100000)}.png"
        filepath = os.path.join(self.cache_path, filename)
        
        if not os.path.exists(self.cache_path):
            os.makedirs(self.cache_path)
            
        screenshot = self.viewer.export_figure(path=filepath, scale_factor=1)
        
        print(f"Screenshot saved to {filepath}")
        # return absolute path for consistency
        filepath = os.path.abspath(filepath)
        return filepath
    
    def save_screenshot_interface(self):
        from qtpy.QtWidgets import QApplication
        from qtpy.QtGui import QPixmap
        import os
        import numpy as np

        # Get the main window of the Napari viewer
        main_window = self.viewer.window._qt_window

        # Create a pixmap of the full interface with the correct scaling
        # Use the device pixel ratio to ensure proper resolution
        pixmap = QPixmap(main_window.size() * main_window.devicePixelRatio())
        pixmap.setDevicePixelRatio(main_window.devicePixelRatio())

        # Render the main window into the pixmap
        main_window.render(pixmap)

        # Generate a filename for the screenshot
        filename = f"screenshot_{np.random.randint(10000)}.png"
        filepath = os.path.join(self.cache_path, filename)

        # Ensure the cache directory exists
        if not os.path.exists(self.cache_path):
            os.makedirs(self.cache_path)

        # Save the screenshot to the file
        pixmap.save(filepath, 'PNG')

        return os.path.abspath(filepath)
        
    def start(self):
        """Start napari and network service"""
        self.viewer = napari.Viewer()
        self.execution_globals['viewer'] = self.viewer  # Make viewer available in execution context

        # Connect the viewer close event to ensure proper cleanup
        # Use the window's close event instead of destroyed signal
        self.viewer.window._qt_window.closeEvent = self._create_close_event_handler(
            self.viewer.window._qt_window.closeEvent
        )

        self._start_network_server()
        print(f"Napari service running on port {self.port}")
        return self.viewer

    def _create_close_event_handler(self, original_close_event):
        """Create a close event handler that wraps the original"""
        def close_event_handler(event):
            # Call the original close event
            original_close_event(event)
            # Then trigger our cleanup
            self._on_viewer_closed()
        return close_event_handler

    def _on_viewer_closed(self):
        """Handle viewer window being closed"""
        print("Viewer closed, stopping service and exiting...", flush=True)

        # Mark viewer as closed to prevent double-close attempts
        self.viewer_closed = True

        # Stop the network server but don't try to close the viewer again
        self.running = False
        if self.server_socket:
            try:
                # Set SO_LINGER to 0 to force immediate close and release port
                self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                self.server_socket.shutdown(socket.SHUT_RDWR)
                self.server_socket.close()
            except Exception as e:
                print(f"Error closing socket: {e}", flush=True)
        print("Napari service stopped", flush=True)

        # Gracefully quit the Qt application instead of force killing
        # This allows proper cleanup of the Qt event loop
        app = QApplication.instance()
        if app:
            print("Requesting Qt application to quit gracefully...", flush=True)
            # Use a short timer to allow this method to complete before quitting
            QTimer.singleShot(100, app.quit)
        else:
            print("No QApplication instance found, using fallback exit", flush=True)
            # Fallback if no app instance (shouldn't happen in normal operation)
            sys.exit(0)
    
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
                                yield command, client_socket, True  # Success
                            except json.JSONDecodeError as e:
                                print(f"JSON decode error: {e}")
                                yield None, client_socket, False
                            
                        
                        # client_socket.close()
                        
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
        command, client_socket, success = data
        if success and command:
            self.command_received.emit((command, client_socket))
            # client_socket.close()

    def _handle_command_ori(self, command_data):
        """Handle commands in main GUI thread"""
        command, client_socket = command_data
        cmd_type = command.get('type')
        
        try:
            if cmd_type == 'execute_python' or cmd_type == 'exec':
                # Execute arbitrary Python code
                code = command.get('code', '')
                self._execute_python_code(code, command.get('async', False))
                
            elif cmd_type == 'import':
                # Import additional modules into execution context
                module_name = command.get('module')
                alias = command.get('alias', module_name)
                self._import_module(module_name, alias)
                
            elif cmd_type == 'close':
                self.stop()
                print("Service closed")
                
        except Exception as e:
            print(f"Error handling command {cmd_type}: {e}")
            traceback.print_exc()
    
    def _handle_command(self, command_data):
        """Handle commands in main GUI thread and report output/errors back to the client socket"""
        command, client_socket = command_data
        cmd_type = command.get('type')

        try:
            if cmd_type == 'execute_python' or cmd_type == 'exec':
                # Execute arbitrary Python code
                code = command.get('code', '')
                async_execution = command.get('async', False)
                output = self._execute_python_code(code, async_execution)
                
                #save the viewer screeshot to a 400 * 300 image
                file_path = self.save_screenshot_viewer()
                    
                # Send execution output back to the client
                response = {
                    "status": "success",
                    "type": cmd_type,
                    "output": output,
                    "screenshot": file_path
                }
                client_socket.sendall(json.dumps(response).encode('utf-8'))

            elif cmd_type == 'import':
                # Import additional modules into execution context
                module_name = command.get('module')
                alias = command.get('alias', module_name)
                self._import_module(module_name, alias)
                
                # Send success response back to the client
                response = {
                    "status": "success",
                    "type": cmd_type,
                    "module": module_name,
                    "alias": alias
                }
                client_socket.sendall(json.dumps(response).encode('utf-8'))

            elif cmd_type == 'close':
                self.stop()
                print("Service closed")
                
                # Notify the client that the service was closed
                response = {
                    "status": "success",
                    "type": cmd_type,
                    "message": "Service closed"
                }
                client_socket.sendall(json.dumps(response).encode('utf-8'))

        except Exception as e:
            # Handle errors and send them back to the client
            error_response = {
                "status": "error",
                "type": cmd_type,
                "message": str(e),
                "traceback": traceback.format_exc()
            }
            client_socket.sendall(json.dumps(error_response).encode('utf-8'))
            print(f"Error handling command {cmd_type}: {e}")
            traceback.print_exc()

        finally:
            # Ensure the socket is safely closed after sending the response
            if client_socket:
                client_socket.close()
    
    def _execute_python_code(self, code, async_execution=False):
        """Execute arbitrary Python code with access to napari viewer"""
        if not code:
            print("No code provided")
            return
            
        if async_execution:
            return self._execute_code_async(code)
        else:
            return self._execute_code_sync(code)
    
    def _execute_code_sync(self, code):
        """Execute code synchronously in main thread"""
        import io
        import contextlib
        
        # Capture stdout
        stdout_buffer = io.StringIO()
        
        try:
            # Update the viewer reference in globals
            self.execution_globals['viewer'] = self.viewer
            
            # Execute the code with stdout captured
            with contextlib.redirect_stdout(stdout_buffer):
                exec(code, self.execution_globals)
            
            captured_output = stdout_buffer.getvalue()
            success_msg = f"Code executed successfully - {code[:50]}{'...' if len(code) > 50 else ''}"
            if captured_output.strip():
                success_msg += f"\nOutput:\n{captured_output}"
            
            print(f"Executed code successfully: {code[:50]}{'...' if len(code) > 50 else ''}")
            return success_msg
            
        except Exception as e:
            captured_output = stdout_buffer.getvalue()
            error_msg = f"Error executing code: {e}"
            if captured_output.strip():
                error_msg += f"\nOutput before error:\n{captured_output}"
                
            print(f"Error executing code: {e}")
            traceback_str = traceback.format_exc()
            print(f"Traceback:\n{traceback_str}")
            return error_msg
    
    def _execute_code_async(self, code):
        """Execute code asynchronously in background thread"""
        @thread_worker
        def code_executor():
            import io
            import contextlib
            
            # Capture stdout
            stdout_buffer = io.StringIO()
            
            try:
                # Create a copy of globals for thread safety
                thread_globals = self.execution_globals.copy()
                thread_globals['viewer'] = self.viewer
                
                # Execute the code with stdout captured
                with contextlib.redirect_stdout(stdout_buffer):
                    exec(code, thread_globals)
                
                captured_output = stdout_buffer.getvalue()
                success_msg = "Code executed successfully"
                if captured_output.strip():
                    success_msg += f"\nOutput:\n{captured_output}"
                    print(success_msg)
                return True, success_msg
                
            except Exception as e:
                captured_output = stdout_buffer.getvalue()
                error_msg = f"Error executing code: {str(e)}"
                if captured_output.strip():
                    error_msg += f"\nOutput before error:\n{captured_output}"
                return False, error_msg
                
        worker = code_executor()
        worker.returned.connect(
            lambda result: print(f"Async execution result: {result[1]}")
        )
        worker.start()
        
        # Return a message indicating async execution started
        return "Async code execution started"
    
    def _import_module(self, module_name, alias=None):
        """Import a module into the execution context"""
        try:
            if alias is None:
                alias = module_name
                
            # Import the module
            imported_module = __import__(module_name)
            
            # Handle nested imports (e.g., 'scipy.ndimage')
            components = module_name.split('.')
            for comp in components[1:]:
                imported_module = getattr(imported_module, comp)
            
            # Add to execution globals
            self.execution_globals[alias] = imported_module
            print(f"Imported {module_name} as {alias}")
            
        except ImportError as e:
            print(f"Failed to import {module_name}: {e}")
        except Exception as e:
            print(f"Error importing {module_name}: {e}")
    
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
        # Only close the viewer if it hasn't been closed already
        # This prevents RuntimeError when viewer is closed by user
        if self.viewer and not self.viewer_closed:
            try:
                self.viewer.close()
            except RuntimeError as e:
                # Viewer may have already been deleted
                print(f"Viewer already closed: {e}")
        print("Napari service stopped")

# # Start the service
# if __name__ == "__main__":
#     service = NapariService()
#     viewer = service.start()
    
#     try:
#         napari.run()
#     finally:
#         service.stop()


def is_service_running(host='localhost', port=12345):
    """Check if service is running"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except:
        return False

def _send_message_with_response(message):
    """Send message and wait for response"""
    try:
        message_bytes = message.encode('utf-8')
        message_length = len(message_bytes)
    
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(10)

        host = 'localhost'  # Replace with actual host if needed
        port = 12345
        try:
            sock.connect((host, port))
        
            # Send message with length prefix
            length_prefix = struct.pack('!I', message_length)
            sock.sendall(length_prefix + message_bytes)
        
        finally:
            sock.close()
        
    except Exception as e:
        print(f"Failed to send message: {e}")
        return False, None

if __name__ == "__main__":
    if is_service_running():
        # send a close command to the service
        close_command = {
            'type': 'close'
        }
        _send_message_with_response(json.dumps(close_command))

    service = NapariService()
    viewer = service.start()

    # Get the QApplication instance for graceful shutdown
    # The app instance is used by _on_viewer_closed() to call app.quit()
    app = QApplication.instance()
    if app:
        # Run the Qt event loop
        # When app.quit() is called in _on_viewer_closed(), this will exit gracefully
        app.exec_()

    # Cleanup after Qt event loop exits
    print("Qt event loop exited, performing final cleanup...", flush=True)
    service.stop()
