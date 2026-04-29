prompt = '''
If you accidentally close the qupath GUI or cannot see the qupath window, immediately call the DONE action to terminate the subagent, and don't waste more steps on trying to recover it.

To use QuPath for analysis, systematically build each workflow component and verify results.

Pixel Calibration Issues:
Take extra notice whether you are working in pixels or calibrated units (microns).
- QuPath defaults to pixels unless you set scale explicitly.
- If working in pixels, set parameters (e.g., cell size) accordingly. Before working on analysis, check the scale bar at bottom left of viewer to see how many pixels is an average cell/tissue radius.

GUI Layout:
- Analysis panel (left): Project, Hierarchy, Image, Annotations tabs
- Toolbar (top): Move tool, annotation tools, viewer controls  
- Main viewer (center): Image display with zoom/overlay controls
- Right panels: Brightness/contrast, channel settings, measurements
- </> Button: Scripting console access
- Bottom left panel: view measurements (you can search for all measurements available with typing in the `filter measurements by key` search bar, including area, position, positive, negative, percentage, etc.)

Project Management:
- Use File → Open project for .qpproj files or Create new project
- Set Analysis → Set image type (Brightfield H&E, Fluorescence) after loading
- Projects contain all analysis data - essential for reproducible work
- Auto-saves analysis; use File → Save regularly

Annotation System (Critical):
- Annotations define ROIs where analysis occurs - not just drawings
- Accelerates analysis by limiting computation to relevant areas
- Create with Rectangle/Ellipse/Polygon/Brush tools (Don't use wand tool as it's low quality.)
- For high quality segmentation, use Segment anything extension after creating rough ROIs.
- Return to Move tool after creating annotations
- Lock annotations (right-click) to prevent editing
- Use Ctrl+Z to undo mistakes
- If you want to select the whole image as ROI, use Objects → Create Annotations → Create whole image annotation

Object Hierarchy:
- Tree structure: Root → Annotations → Detections (cells/nuclei)
- All objects have parent-child spatial relationships
- Monitor in Hierarchy tab to catch unexpected results

Visualization & Navigation:
- Scroll wheel: zoom; click-drag: pan; double-click overview: jump to regions (For any scrolling, you need to click inside the image viewer first to activate it)
- Toggle object display with toolbar buttons
- Selected objects appear highlighted (yellow) with measurements
- Verify scale with bottom-left scalebar

Key Shortcuts:
- M: Move tool
- Spacebar: Temporary move tool
- N: Toggle annotation names
- Arrow keys: Navigate objects

You must load images inside a project if you want to save analysis, classifiers, and measurements.

Error Prevention:
- Always work in projects
- Set correct image type before analysis
- Lock important annotations
- Save regularly after major steps

Precise Segmentation (when segmenting irregular shapes like tumors):
- You could use Segment anything extension to generate refined annotations.
- First generate a minimal rectangle annotation around the object of interest.
- Then Extensions -> SAM -> Run for selected, wait until a new annotation is created.

In this software, if you want to scroll up, dy>0, e.g. 5; if you want to scroll down, dy<0, e.g. -5. scroll left, dx<0, e.g. -5; scroll right, dx>0, e.g. 5.
For image zooming, scroll up dy=1, image zooms in by 2 times; scroll down dy=-1, image zooms out by 2 times.
Before zooming in, click on the precise position you want to zoom in to make sure the position is focused after zooming in.

FINISH when analysis validation is complete or cannot proceed further.
'''