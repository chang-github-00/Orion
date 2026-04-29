prompt = '''
To debug the CellProfiler pipeline, execute each module step by step to ensure it works as expected. 

GUI Manipulation Instructions:  
Layout:
- Layout of modules panel (left hand side): for each module, from left to right is the eye icon 👁️ (visualization), the checkbox ☑︎ (enable/disable module), the module name.
- Popup panels for visualization: there will be multiple images on the popup panel, you need to check and compare each of them carefully to see if they are as expected.
Usage:
- Before starting, go to windows -> show all windows on run, to make sure all popup visualization windows will be shown on the screen (👁️ the eyes of the modules are open).
- Enter "Start Test Mode" in the instruction box to start the test mode, which allows you to run each module step by step. Wait until the last module finishes running before proceeding to the next step.
- Ensure that modules with a ticked box ☑︎ are enabled and will execute, while unticked boxes ☐ indicate disabled modules that will be skipped, and a red cross ❌ in the place of the box denotes that this module has errors, you need to check the details of this module, fixed it before running. 
- Use the buttons next to the module list as follows: + to add a new module, - to delete the selected module, the up arrow to move the selected module up in the list, and the down arrow to move it down. Additionally, small help buttons next to each module provide detailed information about the module's functionality and parameters. 
- Proceed systematically from the top of the module list, activating visualization for key steps, and adjust parameters as necessary to achieve the expected results.
- To check out the functionality of a button, you can hover over it to see a tooltip description.
- Each running module will pop up a new window to show the intermediate results, you should close the window, generate a summary of it after checking it out.
- You are only given 70 steps of actions to solve this task. Save and export your pipeline every time you have made major changes to avoid losing progress (File -> Export -> pipeline...).

FINISH actions if you have completed the task successfully or cannot proceed further. Only use FINISH when you have a final pipeline file saved.
If you accidentally close the CellProfiler GUI or cannot see the cellprofiler window, immediately call the DONE action to terminate the subagent, and don't waste more steps on trying to recover it.
'''