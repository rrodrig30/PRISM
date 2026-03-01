/**
 * viewer3d.js - VTK.js 3D Volume Viewer for RITE-NOW
 *
 * Handles 3D volume rendering with support for volume rendering, surface rendering,
 * MIP (Maximum Intensity Projection), camera presets, structure visibility,
 * and color overlay for subtraction imaging.
 *
 * Requires VTK.js loaded via CDN.
 *
 * @module Viewer3D
 */

/**
 * 3D volume viewer using VTK.js for medical image rendering.
 */
class Viewer3D {
  constructor() {
    /** @type {HTMLElement|null} Container element for rendering */
    this.container = null;

    /** @type {Object|null} VTK.js full screen renderer */
    this.fullScreenRenderer = null;

    /** @type {Object|null} VTK.js renderer */
    this.renderer = null;

    /** @type {Object|null} VTK.js render window */
    this.renderWindow = null;

    /** @type {Object|null} VTK.js interactor */
    this.interactor = null;

    /** @type {Object|null} VTK.js OpenGL render window */
    this.openGLRenderWindow = null;

    /** @type {string|null} Current study ID */
    this.studyId = null;

    /** @type {string} Current render mode: 'volume', 'surface', 'mip' */
    this.renderMode = 'volume';

    /** @type {Object|null} Volume actor */
    this.volumeActor = null;

    /** @type {Object|null} Volume mapper */
    this.volumeMapper = null;

    /** @type {Map<string, Object>} Structure actors by label ID */
    this.structureActors = new Map();

    /** @type {Object|null} Overlay actor for subtraction */
    this.overlayActor = null;

    /** @type {boolean} Whether overlay is enabled */
    this.overlayEnabled = false;

    /** @type {number} Volume opacity (0-1) */
    this.opacity = 1.0;

    /** @type {boolean} Whether viewer is initialized */
    this.initialized = false;

    /** @type {number|null} Animation interval ID */
    this.rotationAnimationId = null;

    /** @type {boolean} Whether WebGL is supported */
    this.webGLSupported = true;

    console.log('[Viewer3D] Initialized');
  }

  /**
   * Initialize the 3D viewer in a container element.
   *
   * @param {string} containerElementId - ID of the container element
   * @returns {Promise<void>}
   */
  async init(containerElementId) {
    this.container = document.getElementById(containerElementId);

    if (!this.container) {
      throw new Error(`Container element with ID '${containerElementId}' not found`);
    }

    // Check if VTK.js is available
    if (typeof vtk === 'undefined') {
      throw new Error('VTK.js library not loaded. Include via CDN.');
    }

    // Check WebGL support
    if (!this.checkWebGLSupport()) {
      this.webGLSupported = false;
      throw new Error('WebGL is not supported in this browser');
    }

    try {
      // Create full screen renderer
      this.fullScreenRenderer = vtk.Rendering.Misc.vtkFullScreenRenderWindow.newInstance({
        container: this.container,
        background: [0, 0, 0]
      });

      this.renderer = this.fullScreenRenderer.getRenderer();
      this.renderWindow = this.fullScreenRenderer.getRenderWindow();
      this.openGLRenderWindow = this.fullScreenRenderer.getOpenGLRenderWindow();
      this.interactor = this.renderWindow.getInteractor();

      // Set up camera
      const camera = this.renderer.getActiveCamera();
      camera.setPosition(0, 0, -500);
      camera.setFocalPoint(0, 0, 0);
      camera.setViewUp(0, -1, 0);

      // Set up interactor style for 3D manipulation
      this.interactor.setInteractorStyle(
        vtk.Interaction.Style.vtkInteractorStyleTrackballCamera.newInstance()
      );

      this.initialized = true;

      console.log('[Viewer3D] Viewer initialized:', containerElementId);

    } catch (error) {
      console.error('[Viewer3D] Failed to initialize:', error);
      throw error;
    }
  }

  /**
   * Check if WebGL is supported.
   *
   * @returns {boolean} True if WebGL is supported
   * @private
   */
  checkWebGLSupport() {
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
      return !!gl;
    } catch (error) {
      return false;
    }
  }

  /**
   * Load and render a 3D scene.
   *
   * @param {string} studyId - Study identifier
   * @param {string} mode - Render mode: 'volume', 'surface', 'mip'
   * @param {Array<string>} [structures] - List of structure label IDs to show
   * @returns {Promise<void>}
   */
  async loadScene(studyId, mode = 'volume', structures = []) {
    if (!this.initialized) {
      throw new Error('Viewer not initialized. Call init() first.');
    }

    this.studyId = studyId;
    this.renderMode = mode;

    console.log(`[Viewer3D] Loading scene: study=${studyId}, mode=${mode}`);

    try {
      // Fetch 3D data from API
      const url = `/api/study/${studyId}/3d?mode=${encodeURIComponent(mode)}`;
      const response = await fetch(url);

      if (!response.ok) {
        throw new Error(`Failed to fetch 3D data: ${response.statusText}`);
      }

      const data = await response.json();

      // Clear existing scene
      this.clearScene();

      // Load volume data
      if (data.volume_data) {
        await this.loadVolumeData(data.volume_data, mode);
      }

      // Load structure data
      if (data.structures && structures.length > 0) {
        await this.loadStructures(data.structures, structures);
      }

      // Render the scene
      this.render();

    } catch (error) {
      console.error('[Viewer3D] Failed to load scene:', error);
      throw error;
    }
  }

  /**
   * Load volume data into the scene.
   *
   * @param {Object} volumeData - Volume data from API
   * @param {string} mode - Render mode
   * @private
   */
  async loadVolumeData(volumeData, mode) {
    const { data, dimensions, spacing, origin } = volumeData;

    // Decode base64 volume data
    const binaryString = atob(data);
    const bytes = new Uint8Array(binaryString.length);
    for (let i = 0; i < binaryString.length; i++) {
      bytes[i] = binaryString.charCodeAt(i);
    }

    // Convert to appropriate array type (Int16 for CT)
    const volumeArray = new Int16Array(bytes.buffer);

    // Create VTK image data
    const imageData = vtk.Common.DataModel.vtkImageData.newInstance();
    imageData.setDimensions(dimensions);
    imageData.setSpacing(spacing);
    imageData.setOrigin(origin);

    const dataArray = vtk.Common.Core.vtkDataArray.newInstance({
      numberOfComponents: 1,
      values: volumeArray
    });

    imageData.getPointData().setScalars(dataArray);

    // Create volume mapper
    this.volumeMapper = vtk.Rendering.Core.vtkVolumeMapper.newInstance();
    this.volumeMapper.setInputData(imageData);

    // Set render mode specific properties
    if (mode === 'mip') {
      this.volumeMapper.setBlendModeToMaximumIntensity();
    } else {
      this.volumeMapper.setBlendModeToComposite();
    }

    // Create volume actor
    this.volumeActor = vtk.Rendering.Core.vtkVolume.newInstance();
    this.volumeActor.setMapper(this.volumeMapper);

    // Set up color and opacity transfer functions
    this.setupTransferFunctions(this.volumeActor, mode);

    // Add to renderer
    this.renderer.addVolume(this.volumeActor);

    console.log('[Viewer3D] Volume data loaded');
  }

  /**
   * Set up color and opacity transfer functions for volume rendering.
   *
   * @param {Object} actor - Volume actor
   * @param {string} mode - Render mode
   * @private
   */
  setupTransferFunctions(actor, mode) {
    const property = actor.getProperty();

    // Color transfer function (grayscale)
    const ctfun = vtk.Rendering.Core.vtkColorTransferFunction.newInstance();
    ctfun.addRGBPoint(-1000, 0.0, 0.0, 0.0);
    ctfun.addRGBPoint(-500, 0.3, 0.3, 0.3);
    ctfun.addRGBPoint(0, 0.5, 0.5, 0.5);
    ctfun.addRGBPoint(500, 0.8, 0.8, 0.8);
    ctfun.addRGBPoint(1000, 1.0, 1.0, 1.0);

    property.setRGBTransferFunction(0, ctfun);

    // Opacity transfer function
    const ofun = vtk.Common.DataModel.vtkPiecewiseFunction.newInstance();

    if (mode === 'mip') {
      // MIP: uniform opacity
      ofun.addPoint(-1000, 0.0);
      ofun.addPoint(100, 1.0);
      ofun.addPoint(3000, 1.0);
    } else if (mode === 'surface') {
      // Surface: sharp opacity transition
      ofun.addPoint(-1000, 0.0);
      ofun.addPoint(-500, 0.0);
      ofun.addPoint(-450, 1.0);
      ofun.addPoint(3000, 1.0);
    } else {
      // Volume: gradual opacity ramp
      ofun.addPoint(-1000, 0.0);
      ofun.addPoint(-500, 0.0);
      ofun.addPoint(0, 0.2);
      ofun.addPoint(100, 0.4);
      ofun.addPoint(500, 0.8);
      ofun.addPoint(1000, 1.0);
    }

    property.setScalarOpacity(0, ofun);

    // Set interpolation
    property.setInterpolationTypeToLinear();
    property.setShade(true);
    property.setAmbient(0.3);
    property.setDiffuse(0.6);
    property.setSpecular(0.3);
    property.setSpecularPower(20);
  }

  /**
   * Load structure meshes (segmentation surfaces).
   *
   * @param {Object} structuresData - Structures data from API
   * @param {Array<string>} structuresToShow - Label IDs to display
   * @private
   */
  async loadStructures(structuresData, structuresToShow) {
    for (const labelId of structuresToShow) {
      if (!structuresData[labelId]) {
        console.warn(`[Viewer3D] Structure ${labelId} not found in data`);
        continue;
      }

      const structureData = structuresData[labelId];
      const { vertices, faces, color } = structureData;

      // Create polydata
      const polydata = vtk.Common.DataModel.vtkPolyData.newInstance();

      // Set points
      const points = vtk.Common.Core.vtkPoints.newInstance();
      points.setData(Float32Array.from(vertices), 3);
      polydata.setPoints(points);

      // Set polygons
      const polys = vtk.Common.Core.vtkCellArray.newInstance();
      polys.setData(Uint32Array.from(faces));
      polydata.setPolys(polys);

      // Create mapper
      const mapper = vtk.Rendering.Core.vtkMapper.newInstance();
      mapper.setInputData(polydata);

      // Create actor
      const actor = vtk.Rendering.Core.vtkActor.newInstance();
      actor.setMapper(mapper);

      // Set color
      if (color) {
        actor.getProperty().setColor(color[0], color[1], color[2]);
      }

      actor.getProperty().setOpacity(0.7);

      // Store actor
      this.structureActors.set(labelId, actor);

      // Add to renderer
      this.renderer.addActor(actor);

      console.log(`[Viewer3D] Loaded structure: ${labelId}`);
    }
  }

  /**
   * Set render mode.
   *
   * @param {string} mode - 'volume', 'surface', or 'mip'
   */
  setRenderMode(mode) {
    const validModes = ['volume', 'surface', 'mip'];

    if (!validModes.includes(mode)) {
      console.warn(`[Viewer3D] Invalid render mode: ${mode}`);
      return;
    }

    this.renderMode = mode;

    // Update volume mapper if exists
    if (this.volumeMapper && this.volumeActor) {
      if (mode === 'mip') {
        this.volumeMapper.setBlendModeToMaximumIntensity();
      } else {
        this.volumeMapper.setBlendModeToComposite();
      }

      // Update transfer functions
      this.setupTransferFunctions(this.volumeActor, mode);

      this.render();
    }

    console.log(`[Viewer3D] Render mode set to: ${mode}`);
  }

  /**
   * Set camera to a preset view.
   *
   * @param {string} preset - 'anterior', 'posterior', 'left', 'right', 'superior', 'inferior'
   */
  setCameraPreset(preset) {
    if (!this.renderer) return;

    const camera = this.renderer.getActiveCamera();
    const focalPoint = [0, 0, 0];
    const distance = 500;

    const presets = {
      anterior: {
        position: [0, 0, -distance],
        viewUp: [0, -1, 0]
      },
      posterior: {
        position: [0, 0, distance],
        viewUp: [0, -1, 0]
      },
      left: {
        position: [-distance, 0, 0],
        viewUp: [0, -1, 0]
      },
      right: {
        position: [distance, 0, 0],
        viewUp: [0, -1, 0]
      },
      superior: {
        position: [0, -distance, 0],
        viewUp: [0, 0, 1]
      },
      inferior: {
        position: [0, distance, 0],
        viewUp: [0, 0, -1]
      }
    };

    if (!presets[preset]) {
      console.warn(`[Viewer3D] Invalid camera preset: ${preset}`);
      return;
    }

    const { position, viewUp } = presets[preset];

    camera.setPosition(...position);
    camera.setFocalPoint(...focalPoint);
    camera.setViewUp(...viewUp);

    this.renderer.resetCamera();
    this.render();

    console.log(`[Viewer3D] Camera set to: ${preset}`);
  }

  /**
   * Set volume opacity.
   *
   * @param {number} value - Opacity value (0-1)
   */
  setOpacity(value) {
    const opacity = Math.max(0, Math.min(1, value));
    this.opacity = opacity;

    if (this.volumeActor) {
      this.volumeActor.getProperty().setOpacity(opacity);
      this.render();
    }

    console.log(`[Viewer3D] Opacity set to: ${opacity}`);
  }

  /**
   * Toggle visibility of a segmentation structure.
   *
   * @param {string} labelId - Structure label ID
   * @param {boolean} visible - Visibility state
   */
  toggleStructure(labelId, visible) {
    const actor = this.structureActors.get(labelId);

    if (!actor) {
      console.warn(`[Viewer3D] Structure ${labelId} not found`);
      return;
    }

    actor.setVisibility(visible);
    this.render();

    console.log(`[Viewer3D] Structure ${labelId} visibility: ${visible}`);
  }

  /**
   * Toggle subtraction color overlay.
   *
   * @param {boolean} enabled - Enable overlay
   */
  toggleOverlay(enabled) {
    this.overlayEnabled = enabled;

    if (enabled && !this.overlayActor) {
      // Load overlay data if not already loaded
      this.loadOverlayData();
    } else if (this.overlayActor) {
      this.overlayActor.setVisibility(enabled);
      this.render();
    }

    console.log(`[Viewer3D] Overlay enabled: ${enabled}`);
  }

  /**
   * Load overlay data for subtraction visualization.
   *
   * @private
   */
  async loadOverlayData() {
    if (!this.studyId) return;

    try {
      const url = `/api/study/${this.studyId}/overlay3d`;
      const response = await fetch(url);

      if (!response.ok) {
        console.warn('[Viewer3D] No overlay data available');
        return;
      }

      const data = await response.json();

      // Create overlay actor (similar to volume loading)
      // Implementation depends on backend overlay format

      console.log('[Viewer3D] Overlay data loaded');

    } catch (error) {
      console.error('[Viewer3D] Failed to load overlay:', error);
    }
  }

  /**
   * Take a snapshot of the current view.
   *
   * @returns {string} PNG data URL
   */
  takeSnapshot() {
    if (!this.openGLRenderWindow) {
      throw new Error('Viewer not initialized');
    }

    // Render to ensure up-to-date
    this.render();

    // Capture canvas content
    const canvas = this.openGLRenderWindow.getCanvas();
    const dataURL = canvas.toDataURL('image/png');

    console.log('[Viewer3D] Snapshot captured');

    return dataURL;
  }

  /**
   * Start automatic rotation animation.
   *
   * @param {number} [speed=1] - Rotation speed multiplier
   */
  startRotationAnimation(speed = 1) {
    if (this.rotationAnimationId) {
      this.stopRotationAnimation();
    }

    const camera = this.renderer.getActiveCamera();
    const focalPoint = camera.getFocalPoint();
    const position = camera.getPosition();

    let angle = 0;
    const radius = Math.sqrt(
      Math.pow(position[0] - focalPoint[0], 2) +
      Math.pow(position[2] - focalPoint[2], 2)
    );

    const animate = () => {
      angle += 0.01 * speed;

      const newX = focalPoint[0] + radius * Math.sin(angle);
      const newZ = focalPoint[2] + radius * Math.cos(angle);

      camera.setPosition(newX, position[1], newZ);

      this.render();

      this.rotationAnimationId = requestAnimationFrame(animate);
    };

    animate();

    console.log('[Viewer3D] Rotation animation started');
  }

  /**
   * Stop automatic rotation animation.
   */
  stopRotationAnimation() {
    if (this.rotationAnimationId) {
      cancelAnimationFrame(this.rotationAnimationId);
      this.rotationAnimationId = null;
      console.log('[Viewer3D] Rotation animation stopped');
    }
  }

  /**
   * Render the scene.
   *
   * @private
   */
  render() {
    if (this.renderWindow) {
      this.renderWindow.render();
    }
  }

  /**
   * Clear the scene (remove all actors).
   *
   * @private
   */
  clearScene() {
    // Remove volume actor
    if (this.volumeActor) {
      this.renderer.removeVolume(this.volumeActor);
      this.volumeActor = null;
      this.volumeMapper = null;
    }

    // Remove structure actors
    this.structureActors.forEach((actor, labelId) => {
      this.renderer.removeActor(actor);
    });
    this.structureActors.clear();

    // Remove overlay actor
    if (this.overlayActor) {
      this.renderer.removeActor(this.overlayActor);
      this.overlayActor = null;
    }

    console.log('[Viewer3D] Scene cleared');
  }

  /**
   * Reset camera to default view.
   */
  resetCamera() {
    if (this.renderer) {
      this.renderer.resetCamera();
      this.render();
      console.log('[Viewer3D] Camera reset');
    }
  }

  /**
   * Resize the viewer (call on window resize).
   */
  resize() {
    if (this.openGLRenderWindow) {
      this.openGLRenderWindow.resize();
      this.render();
    }
  }

  /**
   * Clean up and destroy the viewer.
   */
  destroy() {
    this.stopRotationAnimation();

    this.clearScene();

    if (this.fullScreenRenderer) {
      this.fullScreenRenderer.delete();
      this.fullScreenRenderer = null;
    }

    this.renderer = null;
    this.renderWindow = null;
    this.interactor = null;
    this.openGLRenderWindow = null;
    this.container = null;
    this.initialized = false;

    console.log('[Viewer3D] Destroyed');
  }
}

// Export for global use
if (typeof window !== 'undefined') {
  window.Viewer3D = Viewer3D;

  // Auto-resize on window resize
  window.addEventListener('resize', () => {
    if (window.viewer3d && window.viewer3d.initialized) {
      window.viewer3d.resize();
    }
  });
}

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
  module.exports = Viewer3D;
}
