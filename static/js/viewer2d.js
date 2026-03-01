/**
 * viewer2d.js - Cornerstone.js 2D Slice Viewer for RITE-NOW
 *
 * Handles 2D slice visualization with window/level adjustment, slice navigation,
 * overlay modes (subtraction, segmentation), and HU value display.
 *
 * Requires Cornerstone.js, CornerstoneTools, and CornerstoneMath loaded via CDN.
 *
 * @module Viewer2D
 */

/**
 * 2D slice viewer using Cornerstone.js for medical image display.
 */
class Viewer2D {
  constructor() {
    /** @type {HTMLElement|null} Canvas element for rendering */
    this.element = null;

    /** @type {string|null} Current study ID */
    this.studyId = null;

    /** @type {string|null} Current phase */
    this.phase = null;

    /** @type {number} Current slice index */
    this.sliceIndex = 0;

    /** @type {number} Total number of slices */
    this.totalSlices = 0;

    /** @type {string} Current overlay mode: 'none', 'subtraction', 'segmentation' */
    this.overlayMode = 'none';

    /** @type {Object} Slice cache for smooth scrolling */
    this.sliceCache = new Map();

    /** @type {number} Maximum cached slices */
    this.maxCacheSize = 20;

    /** @type {Array<string>} LRU cache key order */
    this.cacheOrder = [];

    /** @type {boolean} Whether viewer is initialized */
    this.initialized = false;

    /** @type {Function|null} Callback for slice change events */
    this.onSliceChangeCallback = null;

    /** @type {boolean} Show crosshair cursor */
    this.crosshairMode = false;

    /** @type {Object} Current viewport settings */
    this.viewport = {
      windowCenter: 50,
      windowWidth: 400,
      zoom: 1.0,
      pan: { x: 0, y: 0 }
    };

    /** @type {Object} Mouse interaction state */
    this.mouseState = {
      isDown: false,
      button: null,
      startX: 0,
      startY: 0,
      startWindowCenter: 0,
      startWindowWidth: 0,
      startZoom: 1.0,
      startPan: { x: 0, y: 0 }
    };

    /** @type {Object} Current mouse position for HU display */
    this.mousePosition = { x: 0, y: 0 };

    /** @type {boolean} Loading state */
    this.isLoading = false;

    console.log('[Viewer2D] Initialized');
  }

  /**
   * Initialize the viewer on a canvas element.
   *
   * @param {string} canvasElementId - ID of the canvas element
   * @returns {Promise<void>}
   */
  async init(canvasElementId) {
    this.element = document.getElementById(canvasElementId);

    if (!this.element) {
      throw new Error(`Canvas element with ID '${canvasElementId}' not found`);
    }

    // Check if Cornerstone is available
    if (typeof cornerstone === 'undefined') {
      throw new Error('Cornerstone.js library not loaded. Include via CDN.');
    }

    // Enable the element for Cornerstone rendering
    try {
      cornerstone.enable(this.element);
      this.initialized = true;

      // Set up event listeners
      this.setupEventListeners();

      console.log('[Viewer2D] Canvas initialized:', canvasElementId);
    } catch (error) {
      console.error('[Viewer2D] Failed to initialize:', error);
      throw error;
    }
  }

  /**
   * Set up mouse and keyboard event listeners.
   *
   * @private
   */
  setupEventListeners() {
    if (!this.element) return;

    // Mouse events for interaction
    this.element.addEventListener('mousedown', this.handleMouseDown.bind(this));
    this.element.addEventListener('mousemove', this.handleMouseMove.bind(this));
    this.element.addEventListener('mouseup', this.handleMouseUp.bind(this));
    this.element.addEventListener('mouseleave', this.handleMouseLeave.bind(this));
    this.element.addEventListener('wheel', this.handleWheel.bind(this));
    this.element.addEventListener('contextmenu', (e) => e.preventDefault());

    // Cornerstone image rendered event
    this.element.addEventListener('cornerstoneimagerendered', this.handleImageRendered.bind(this));

    console.log('[Viewer2D] Event listeners attached');
  }

  /**
   * Load and display a specific slice.
   *
   * @param {string} studyId - Study identifier
   * @param {string} phase - Phase name (e.g., 'pre', 'arterial', 'venous')
   * @param {number} sliceIndex - Slice index (0-based)
   * @returns {Promise<void>}
   */
  async loadSlice(studyId, phase, sliceIndex) {
    if (!this.initialized) {
      throw new Error('Viewer not initialized. Call init() first.');
    }

    this.isLoading = true;
    this.studyId = studyId;
    this.phase = phase;
    this.sliceIndex = sliceIndex;

    const cacheKey = `${studyId}:${phase}:${sliceIndex}`;

    try {
      // Check cache first
      if (this.sliceCache.has(cacheKey)) {
        console.log(`[Viewer2D] Loading slice from cache: ${cacheKey}`);
        const cachedImage = this.sliceCache.get(cacheKey);
        this.displayImage(cachedImage);
        this.updateCacheOrder(cacheKey);
        this.isLoading = false;
        return;
      }

      // Fetch from API
      const url = `/api/study/${studyId}/slice?phase=${encodeURIComponent(phase)}&index=${sliceIndex}`;
      console.log(`[Viewer2D] Fetching slice: ${url}`);

      const response = await fetch(url);

      if (!response.ok) {
        throw new Error(`Failed to fetch slice: ${response.statusText}`);
      }

      const data = await response.json();

      if (!data.image_data) {
        throw new Error('No image data in response');
      }

      // Parse image data (expected format: base64 or array buffer info)
      const image = await this.parseImageData(data);

      // Cache the image
      this.addToCache(cacheKey, image);

      // Display the image
      this.displayImage(image);

      // Store metadata
      if (data.total_slices !== undefined) {
        this.totalSlices = data.total_slices;
      }

      // Preload adjacent slices for smooth scrolling
      this.preloadAdjacentSlices(studyId, phase, sliceIndex);

    } catch (error) {
      console.error('[Viewer2D] Failed to load slice:', error);
      throw error;
    } finally {
      this.isLoading = false;
    }
  }

  /**
   * Parse image data from API response.
   *
   * @param {Object} data - API response data
   * @returns {Promise<Object>} Cornerstone image object
   * @private
   */
  async parseImageData(data) {
    const { image_data, width, height, window_center, window_width, pixel_spacing } = data;

    // Decode base64 to array buffer
    const binaryString = atob(image_data);
    const bytes = new Uint8Array(binaryString.length);
    for (let i = 0; i < binaryString.length; i++) {
      bytes[i] = binaryString.charCodeAt(i);
    }

    // Convert to Int16Array for CT data
    const pixelData = new Int16Array(bytes.buffer);

    // Create Cornerstone image object
    const image = {
      imageId: `${this.studyId}:${this.phase}:${this.sliceIndex}`,
      minPixelValue: Math.min(...pixelData),
      maxPixelValue: Math.max(...pixelData),
      slope: 1.0,
      intercept: 0,
      windowCenter: window_center || 50,
      windowWidth: window_width || 400,
      render: cornerstone.renderGrayscaleImage,
      getPixelData: () => pixelData,
      rows: height,
      columns: width,
      height: height,
      width: width,
      color: false,
      columnPixelSpacing: pixel_spacing || 1.0,
      rowPixelSpacing: pixel_spacing || 1.0,
      sizeInBytes: pixelData.byteLength
    };

    return image;
  }

  /**
   * Display a Cornerstone image on the canvas.
   *
   * @param {Object} image - Cornerstone image object
   * @private
   */
  displayImage(image) {
    if (!this.element || !this.initialized) return;

    try {
      // Display the image
      cornerstone.displayImage(this.element, image);

      // Apply current viewport settings
      const viewport = cornerstone.getViewport(this.element);
      viewport.voi.windowCenter = this.viewport.windowCenter;
      viewport.voi.windowWidth = this.viewport.windowWidth;
      viewport.scale = this.viewport.zoom;
      viewport.translation = this.viewport.pan;

      cornerstone.setViewport(this.element, viewport);

      // Trigger slice change callback
      if (this.onSliceChangeCallback) {
        this.onSliceChangeCallback(this.getCurrentSliceInfo());
      }

      // Dispatch custom event
      this.dispatchSliceChangeEvent();

    } catch (error) {
      console.error('[Viewer2D] Failed to display image:', error);
      throw error;
    }
  }

  /**
   * Set window/level (contrast/brightness).
   *
   * @param {number} center - Window center
   * @param {number} width - Window width
   */
  setWindowLevel(center, width) {
    if (!this.element || !this.initialized) return;

    this.viewport.windowCenter = center;
    this.viewport.windowWidth = width;

    try {
      const viewport = cornerstone.getViewport(this.element);
      viewport.voi.windowCenter = center;
      viewport.voi.windowWidth = width;
      cornerstone.setViewport(this.element, viewport);
    } catch (error) {
      console.error('[Viewer2D] Failed to set window/level:', error);
    }
  }

  /**
   * Set overlay mode for additional visualizations.
   *
   * @param {string} mode - 'none', 'subtraction', or 'segmentation'
   */
  setOverlayMode(mode) {
    const validModes = ['none', 'subtraction', 'segmentation'];

    if (!validModes.includes(mode)) {
      console.warn(`[Viewer2D] Invalid overlay mode: ${mode}`);
      return;
    }

    this.overlayMode = mode;
    console.log(`[Viewer2D] Overlay mode set to: ${mode}`);

    // Reload current slice with new overlay
    if (this.studyId && this.phase !== null) {
      this.loadSlice(this.studyId, this.phase, this.sliceIndex).catch(error => {
        console.error('[Viewer2D] Failed to reload slice with overlay:', error);
      });
    }
  }

  /**
   * Reset view to default window/level and zoom.
   */
  resetView() {
    this.viewport.windowCenter = 50;
    this.viewport.windowWidth = 400;
    this.viewport.zoom = 1.0;
    this.viewport.pan = { x: 0, y: 0 };

    if (this.element && this.initialized) {
      try {
        const viewport = cornerstone.getViewport(this.element);
        viewport.voi.windowCenter = 50;
        viewport.voi.windowWidth = 400;
        viewport.scale = 1.0;
        viewport.translation = { x: 0, y: 0 };
        cornerstone.setViewport(this.element, viewport);
      } catch (error) {
        console.error('[Viewer2D] Failed to reset view:', error);
      }
    }

    console.log('[Viewer2D] View reset to defaults');
  }

  /**
   * Get current slice information.
   *
   * @returns {Object} Current slice info
   */
  getCurrentSliceInfo() {
    return {
      index: this.sliceIndex,
      total: this.totalSlices,
      phase: this.phase,
      windowCenter: this.viewport.windowCenter,
      windowWidth: this.viewport.windowWidth,
      zoom: this.viewport.zoom,
      overlayMode: this.overlayMode
    };
  }

  /**
   * Navigate to next slice.
   */
  nextSlice() {
    if (this.sliceIndex < this.totalSlices - 1) {
      this.loadSlice(this.studyId, this.phase, this.sliceIndex + 1).catch(error => {
        console.error('[Viewer2D] Failed to load next slice:', error);
      });
    }
  }

  /**
   * Navigate to previous slice.
   */
  previousSlice() {
    if (this.sliceIndex > 0) {
      this.loadSlice(this.studyId, this.phase, this.sliceIndex - 1).catch(error => {
        console.error('[Viewer2D] Failed to load previous slice:', error);
      });
    }
  }

  /**
   * Set callback for slice change events.
   *
   * @param {Function} callback - Callback function
   */
  onSliceChange(callback) {
    if (typeof callback === 'function') {
      this.onSliceChangeCallback = callback;
    }
  }

  /**
   * Toggle crosshair cursor mode.
   *
   * @param {boolean} enabled - Enable crosshair
   */
  toggleCrosshair(enabled) {
    this.crosshairMode = enabled;

    if (this.element) {
      this.element.style.cursor = enabled ? 'crosshair' : 'default';
    }
  }

  /**
   * Get HU value at specific canvas coordinates.
   *
   * @param {number} x - Canvas X coordinate
   * @param {number} y - Canvas Y coordinate
   * @returns {number|null} HU value or null if invalid
   */
  getHUAtPoint(x, y) {
    if (!this.element || !this.initialized) return null;

    try {
      const viewport = cornerstone.getViewport(this.element);
      const image = cornerstone.getEnabledElement(this.element).image;

      if (!image) return null;

      // Convert canvas coordinates to image coordinates
      const point = cornerstone.pageToPixel(this.element, x, y);

      // Check bounds
      if (point.x < 0 || point.x >= image.width || point.y < 0 || point.y >= image.height) {
        return null;
      }

      // Get pixel data
      const pixelData = image.getPixelData();
      const pixelIndex = Math.floor(point.y) * image.width + Math.floor(point.x);

      if (pixelIndex < 0 || pixelIndex >= pixelData.length) {
        return null;
      }

      const pixelValue = pixelData[pixelIndex];
      const hu = pixelValue * image.slope + image.intercept;

      return Math.round(hu);

    } catch (error) {
      console.error('[Viewer2D] Failed to get HU value:', error);
      return null;
    }
  }

  /**
   * Handle mouse down event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseDown(event) {
    event.preventDefault();

    this.mouseState.isDown = true;
    this.mouseState.button = event.button;
    this.mouseState.startX = event.clientX;
    this.mouseState.startY = event.clientY;
    this.mouseState.startWindowCenter = this.viewport.windowCenter;
    this.mouseState.startWindowWidth = this.viewport.windowWidth;
    this.mouseState.startZoom = this.viewport.zoom;
    this.mouseState.startPan = { ...this.viewport.pan };

    // Ctrl+click: show HU value
    if (event.ctrlKey) {
      const hu = this.getHUAtPoint(event.clientX, event.clientY);
      if (hu !== null) {
        console.log(`[Viewer2D] HU value at cursor: ${hu}`);
        this.dispatchHUEvent(hu, event.clientX, event.clientY);
      }
    }
  }

  /**
   * Handle mouse move event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseMove(event) {
    this.mousePosition.x = event.clientX;
    this.mousePosition.y = event.clientY;

    if (!this.mouseState.isDown) {
      // Update HU display if crosshair mode
      if (this.crosshairMode) {
        const hu = this.getHUAtPoint(event.clientX, event.clientY);
        if (hu !== null) {
          this.dispatchHUEvent(hu, event.clientX, event.clientY);
        }
      }
      return;
    }

    const deltaX = event.clientX - this.mouseState.startX;
    const deltaY = event.clientY - this.mouseState.startY;

    // Left button: window/level adjustment
    if (this.mouseState.button === 0) {
      const newCenter = this.mouseState.startWindowCenter + deltaY;
      const newWidth = Math.max(1, this.mouseState.startWindowWidth + deltaX);
      this.setWindowLevel(newCenter, newWidth);
    }

    // Right button: zoom
    if (this.mouseState.button === 2) {
      const zoomFactor = 1 + (deltaY / 100);
      const newZoom = Math.max(0.1, Math.min(10, this.mouseState.startZoom * zoomFactor));
      this.viewport.zoom = newZoom;

      if (this.element && this.initialized) {
        const viewport = cornerstone.getViewport(this.element);
        viewport.scale = newZoom;
        cornerstone.setViewport(this.element, viewport);
      }
    }

    // Middle button: pan
    if (this.mouseState.button === 1) {
      this.viewport.pan.x = this.mouseState.startPan.x + deltaX;
      this.viewport.pan.y = this.mouseState.startPan.y + deltaY;

      if (this.element && this.initialized) {
        const viewport = cornerstone.getViewport(this.element);
        viewport.translation = this.viewport.pan;
        cornerstone.setViewport(this.element, viewport);
      }
    }
  }

  /**
   * Handle mouse up event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseUp(event) {
    this.mouseState.isDown = false;
    this.mouseState.button = null;
  }

  /**
   * Handle mouse leave event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseLeave(event) {
    this.mouseState.isDown = false;
    this.mouseState.button = null;
  }

  /**
   * Handle mouse wheel event for slice scrolling.
   *
   * @param {WheelEvent} event
   * @private
   */
  handleWheel(event) {
    event.preventDefault();

    const delta = Math.sign(event.deltaY);

    if (delta > 0) {
      this.nextSlice();
    } else if (delta < 0) {
      this.previousSlice();
    }
  }

  /**
   * Handle Cornerstone image rendered event.
   *
   * @param {Event} event
   * @private
   */
  handleImageRendered(event) {
    // Can add custom overlay rendering here
    if (this.crosshairMode) {
      this.drawCrosshair(event.detail.canvasContext);
    }
  }

  /**
   * Draw crosshair on canvas.
   *
   * @param {CanvasRenderingContext2D} context
   * @private
   */
  drawCrosshair(context) {
    if (!this.element) return;

    const rect = this.element.getBoundingClientRect();
    const centerX = rect.width / 2;
    const centerY = rect.height / 2;

    context.strokeStyle = '#00FF00';
    context.lineWidth = 1;

    // Vertical line
    context.beginPath();
    context.moveTo(centerX, 0);
    context.lineTo(centerX, rect.height);
    context.stroke();

    // Horizontal line
    context.beginPath();
    context.moveTo(0, centerY);
    context.lineTo(rect.width, centerY);
    context.stroke();
  }

  /**
   * Dispatch slice change event.
   *
   * @private
   */
  dispatchSliceChangeEvent() {
    const event = new CustomEvent('rite-now:slicechange', {
      detail: this.getCurrentSliceInfo(),
      bubbles: true
    });

    document.dispatchEvent(event);
  }

  /**
   * Dispatch HU value event.
   *
   * @param {number} hu - HU value
   * @param {number} x - X coordinate
   * @param {number} y - Y coordinate
   * @private
   */
  dispatchHUEvent(hu, x, y) {
    const event = new CustomEvent('rite-now:hu', {
      detail: { hu, x, y },
      bubbles: true
    });

    document.dispatchEvent(event);
  }

  /**
   * Add image to cache with LRU eviction.
   *
   * @param {string} key - Cache key
   * @param {Object} image - Image object
   * @private
   */
  addToCache(key, image) {
    // Remove oldest if cache is full
    if (this.sliceCache.size >= this.maxCacheSize) {
      const oldestKey = this.cacheOrder.shift();
      this.sliceCache.delete(oldestKey);
    }

    this.sliceCache.set(key, image);
    this.cacheOrder.push(key);
  }

  /**
   * Update cache order for LRU.
   *
   * @param {string} key - Cache key
   * @private
   */
  updateCacheOrder(key) {
    const index = this.cacheOrder.indexOf(key);
    if (index > -1) {
      this.cacheOrder.splice(index, 1);
      this.cacheOrder.push(key);
    }
  }

  /**
   * Preload adjacent slices for smooth scrolling.
   *
   * @param {string} studyId
   * @param {string} phase
   * @param {number} currentIndex
   * @private
   */
  preloadAdjacentSlices(studyId, phase, currentIndex) {
    // Preload next 3 and previous 3 slices
    const indicesToPreload = [];

    for (let i = 1; i <= 3; i++) {
      if (currentIndex + i < this.totalSlices) {
        indicesToPreload.push(currentIndex + i);
      }
      if (currentIndex - i >= 0) {
        indicesToPreload.push(currentIndex - i);
      }
    }

    indicesToPreload.forEach(index => {
      const cacheKey = `${studyId}:${phase}:${index}`;
      if (!this.sliceCache.has(cacheKey)) {
        this.loadSliceInBackground(studyId, phase, index);
      }
    });
  }

  /**
   * Load slice in background for preloading.
   *
   * @param {string} studyId
   * @param {string} phase
   * @param {number} sliceIndex
   * @private
   */
  async loadSliceInBackground(studyId, phase, sliceIndex) {
    const cacheKey = `${studyId}:${phase}:${sliceIndex}`;

    try {
      const url = `/api/study/${studyId}/slice?phase=${encodeURIComponent(phase)}&index=${sliceIndex}`;
      const response = await fetch(url);

      if (!response.ok) return;

      const data = await response.json();
      const image = await this.parseImageData(data);
      this.addToCache(cacheKey, image);

    } catch (error) {
      // Silently fail for background preloading
      console.debug(`[Viewer2D] Preload failed for slice ${sliceIndex}:`, error);
    }
  }

  /**
   * Clear slice cache.
   */
  clearCache() {
    this.sliceCache.clear();
    this.cacheOrder = [];
    console.log('[Viewer2D] Cache cleared');
  }

  /**
   * Clean up and destroy the viewer.
   */
  destroy() {
    if (this.element && this.initialized) {
      try {
        cornerstone.disable(this.element);
      } catch (error) {
        console.error('[Viewer2D] Failed to disable Cornerstone:', error);
      }
    }

    this.clearCache();
    this.element = null;
    this.initialized = false;

    console.log('[Viewer2D] Destroyed');
  }
}

// Export for global use
if (typeof window !== 'undefined') {
  window.Viewer2D = Viewer2D;
}

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
  module.exports = Viewer2D;
}
