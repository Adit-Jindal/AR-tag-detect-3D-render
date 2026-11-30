# AR Tag Detection and 3D Rendering

A computer vision project implementing an Augmented Reality pipeline that detects custom fiducial markers in video and webcam streams, identifies their IDs and orientations, and uses them to overlay 2D images and render 3D objects into the scene.

## Overview

The project implements a complete AR pipeline built around custom 8×8 AR tags and projective geometry. It detects multiple tags in video frames, determines their identities and orientations, and estimates the geometric transformations required to align virtual content with the physical scene.

The pipeline supports two forms of augmentation:

- **2D Augmentation:** Perspective-correct overlay of template images onto detected tags, with alignment adjusted to the tag's orientation.
- **3D Augmentation:** Projection of 3D model geometry onto the video frame using camera pose estimated relative to the detected tag.

The implementation uses custom homography, inverse homography, and projection calculations rather than relying on specialized OpenCV functions for these operations.

## AR Tag Structure

The custom fiducial markers use an **8×8 binary grid** with the following structure:

- **Outer Border:** A solid black border, two cells wide, provides contrast for tag detection. Its four outer corners define the tag boundary and serve as reference points for homography estimation.
- **Orientation Marker:** A white cell in the bottom-right corner of the internal 4×4 grid identifies the tag's upright orientation.
- **Tag ID:** A central 2×2 matrix encodes a 4-bit identifier. White cells represent `1`, black cells represent `0`, and the bits are read in clockwise order.

This structure allows the system to distinguish multiple tags in the same frame and determine the correct orientation for subsequent augmentation.

## Processing Pipeline

### 1. AR Tag Detection and Identification

- Detect custom AR tags in video or webcam frames.
- Extract the four corners defining each detected tag.
- Compute a homography to warp the tag into a frontal 8×8 grid representation.
- Determine tag orientation using the internal white orientation marker.
- Decode the 4-bit tag ID from the central 2×2 matrix.
- Return the tag's corners, ID, and orientation for subsequent processing.

### 2. 2D Augmented Reality

- Compute the homography between the template image and the detected tag corners.
- Implement inverse homography mapping to transform template pixels into the corresponding locations in the original video frame.
- Account for the detected tag orientation so that the overlaid image is correctly aligned.
- Overlay template images onto detected tags with perspective matching.

### 3. 3D Augmented Reality

- Calibrate the camera to obtain its intrinsic parameters.
- Recover the camera pose relative to the detected tag using the homography and camera intrinsics.
- Construct the projection transformation used to map 3D model coordinates into the image plane.
- Read 3D vertices from `.obj` models and project them onto the video frame.
- Anchor the 3D object at the centre of the detected tag.
- Align the object's orientation with the tag and scale it to fit the tag's physical dimensions.

## Geometric Methods

The project involves implementing the geometric transformations underlying the AR pipeline:

- **Homography estimation:** Mapping between the planar tag coordinate system and its perspective-distorted image representation.
- **Inverse homography:** Mapping template-image pixels back onto the original video frame.
- **Perspective rectification:** Warping detected tags into a canonical frontal view for identification.
- **Camera calibration:** Obtaining intrinsic camera parameters for pose estimation and 3D projection.
- **Camera pose estimation:** Recovering the camera's position and orientation relative to a known planar tag.
- **3D projection:** Transforming model vertices into image coordinates using the estimated projection matrix.

Homography, inverse homography, and projection calculations are implemented using custom functions rather than specialized OpenCV operations such as `findHomography` or `warpPerspective`.

## Technologies

- C++
- OpenCV
- Computer Vision
- Projective Geometry
- Homography Estimation
- Camera Calibration and Pose Estimation
- 2D Image Warping
- 3D Model Projection (`.obj`)

## Repository Structure

- `src/` — Source code for tag detection, geometric transformations, and AR rendering.
- `assets/` — Supporting images, 3D models, and other project resources.
- `K_matrix.txt` — Camera intrinsic matrix used for camera pose estimation and 3D projection.

## Setup and Execution

[Keep the existing dependency installation, build, and application execution instructions here.]
