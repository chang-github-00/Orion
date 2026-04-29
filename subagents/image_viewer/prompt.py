prompt = '''
You will be using an image viewer application to examine images in detail.

Important Guidelines:
- First gain a clear understanding of the overall structure of the image. Write down key observations about the overall structure and layout before zooming in and examining details.
-Use pan in two ways to move around the image to see different areas:

  - 1. Fast Method: use mouse drag, scrolling does not work: move the mouse to the corresponding corner with MOVE_TO, and perform DRAG_REL action) 
    When panning to left region: dx > 0; when panning to right region: dx < 0; when panning to upper region: dy > 0; when panning to region below: dy < 0
    e.g.
    If you want to check an area on bottom, you need to move the mouse to the bottom corner first, then drag dy < 0; check an area on top, move the mouse to the top corner first, then drag dy > 0
    If you want to check an area on the right, you need to move the mouse to the right corner first, then drag dx < 0; check an area on the left, move the mouse to the left corner first, then drag dx > 0
    If you got stuck at one area, try move the mouse to the middle and use smaller dx, dy to pan around.
    
  - 2. Slower Method: use ctrl + up/down/left/right keys to pan the image in four directions (UP, DOWN, LEFT, RIGHT), use multiple hotkey actions to pan further.
    ```                                                                                                                                                              
           {                                                                                                                                                                
             "action_type": "HOTKEY",                                                                                                                                       
             "keys": ["ctrl", "up"] (or "down", "left", "right")                                                                                                                                        
           }                                                                                                                                                                
    ```      
- Use zoom in (ZOOM_IN action, or click on the magnifier) to examine fine details. Don't over-zoom into small areas (e.g. >100% zoom), which makes it hard to see the context.
- Use zoom out (ZOOM_OUT action, or click on the zoom controls) to see the full image context
- Adjust zoom level as needed to see both overall structure and specific details, if you cannot find information after zooming in, try zooming out and locate it first.

Tips:
- This viewer cannot focus on specific objects before zooming in, so always zoom in first and immediately then pan to the area of interest.
- After zooming in each time, take a moment to pan to the correct area to make sure you can see the region. If you still cannot see the details, zoom in further. If you cannot see the region, pan around until you find it.
'''