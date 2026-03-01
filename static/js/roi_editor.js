/**
 * roi_editor.js - ROI Drawing Tools for RITE-NOW
 *
 * Provides interactive drawing tools for Region of Interest (ROI) selection
 * on 2D slices for mask editing (Stage 4). Supports rectangle, ellipse, and
 * freehand drawing with overlay visualization.
 *
 * @module ROIEditor
 */

/**
 * ROI Editor for interactive mask editing on 2D slices.
 */
class ROIEditor {
  constructor() {
    /** @type {HTMLCanvasElement|null} Overlay canvas for drawing */
    this.canvas = null;

    /** @type {CanvasRenderingContext2D|null} Canvas rendering context */
    this.ctx = null;

    /** @type {HTMLElement|null} Parent container */
    this.container = null;

    /** @type {string} Current tool: 'rectangle', 'ellipse', 'freehand' */
    this.currentTool = 'rectangle';

    /** @type {boolean} Whether drawing is in progress */
    this.isDrawing = false;

    /** @type {Object} Drawing start point */
    this.startPoint = { x: 0, y: 0 };

    /** @type {Object} Current mouse position */
    this.currentPoint = { x: 0, y: 0 };

    /** @type {Array<Object>} Path points for freehand drawing */
    this.freehandPath = [];

    /** @type {Array<Object>} Completed ROI regions */
    this.rois = [];

    /** @type {Object|null} Current ROI being drawn */
    this.currentROI = null;

    /** @type {number} Current slice index */
    this.currentSlice = 0;

    /** @type {Object} Canvas-to-volume coordinate transformation */
    this.transform = {
      scaleX: 1.0,
      scaleY: 1.0,
      offsetX: 0,
      offsetY: 0,
      volumeWidth: 512,
      volumeHeight: 512
    };

    /** @type {string} ROI drawing color */
    this.drawColor = '#00FF00';

    /** @type {string} Accepted region color */
    this.acceptedColor = '#FF00FF';

    /** @type {number} Overlay opacity */
    this.overlayOpacity = 0.4;

    /** @type {boolean} Whether editor is initialized */
    this.initialized = false;

    /** @type {Array<Object>} Accepted mask overlays */
    this.maskOverlays = [];

    console.log('[ROIEditor] Initialized');
  }

  /**
   * Initialize the ROI editor on a canvas overlay.
   *
   * @param {string} canvasElementId - ID of the overlay canvas element
   * @param {Object} options - Configuration options
   * @param {number} [options.volumeWidth=512] - Volume width in voxels
   * @param {number} [options.volumeHeight=512] - Volume height in voxels
   * @returns {void}
   */
  init(canvasElementId, options = {}) {
    this.canvas = document.getElementById(canvasElementId);

    if (!this.canvas) {
      throw new Error(`Canvas element with ID '${canvasElementId}' not found`);
    }

    this.ctx = this.canvas.getContext('2d');

    if (!this.ctx) {
      throw new Error('Failed to get 2D rendering context');
    }

    this.container = this.canvas.parentElement;

    // Set transform parameters
    if (options.volumeWidth) {
      this.transform.volumeWidth = options.volumeWidth;
    }
    if (options.volumeHeight) {
      this.transform.volumeHeight = options.volumeHeight;
    }

    // Make canvas transparent
    this.canvas.style.pointerEvents = 'auto';
    this.canvas.style.cursor = 'crosshair';

    // Set up event listeners
    this.setupEventListeners();

    // Size canvas to match container
    this.resize();

    this.initialized = true;

    console.log('[ROIEditor] Editor initialized:', canvasElementId);
  }

  /**
   * Set up mouse event listeners for drawing.
   *
   * @private
   */
  setupEventListeners() {
    if (!this.canvas) return;

    this.canvas.addEventListener('mousedown', this.handleMouseDown.bind(this));
    this.canvas.addEventListener('mousemove', this.handleMouseMove.bind(this));
    this.canvas.addEventListener('mouseup', this.handleMouseUp.bind(this));
    this.canvas.addEventListener('mouseleave', this.handleMouseLeave.bind(this));

    // Prevent context menu on right-click
    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    console.log('[ROIEditor] Event listeners attached');
  }

  /**
   * Set the active drawing tool.
   *
   * @param {string} tool - 'rectangle', 'ellipse', or 'freehand'
   */
  setTool(tool) {
    const validTools = ['rectangle', 'ellipse', 'freehand'];

    if (!validTools.includes(tool)) {
      console.warn(`[ROIEditor] Invalid tool: ${tool}`);
      return;
    }

    this.currentTool = tool;

    // Update cursor style
    if (this.canvas) {
      this.canvas.style.cursor = tool === 'freehand' ? 'cell' : 'crosshair';
    }

    console.log(`[ROIEditor] Tool set to: ${tool}`);
  }

  /**
   * Handle mouse down event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseDown(event) {
    if (event.button !== 0) return; // Only left button

    this.isDrawing = true;

    const point = this.getCanvasPoint(event);
    this.startPoint = point;
    this.currentPoint = point;

    if (this.currentTool === 'freehand') {
      this.freehandPath = [point];
    }

    this.currentROI = {
      tool: this.currentTool,
      slice: this.currentSlice,
      startPoint: { ...point },
      confirmed: false
    };
  }

  /**
   * Handle mouse move event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseMove(event) {
    const point = this.getCanvasPoint(event);
    this.currentPoint = point;

    if (!this.isDrawing) {
      return;
    }

    if (this.currentTool === 'freehand') {
      this.freehandPath.push(point);
    }

    // Redraw canvas with current state
    this.redraw();
  }

  /**
   * Handle mouse up event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseUp(event) {
    if (!this.isDrawing) return;

    this.isDrawing = false;

    // Finalize current ROI
    if (this.currentROI) {
      this.currentROI.endPoint = { ...this.currentPoint };

      if (this.currentTool === 'freehand') {
        this.currentROI.path = [...this.freehandPath];

        // Close the path
        if (this.freehandPath.length > 2) {
          this.freehandPath.push({ ...this.freehandPath[0] });
        }
      }

      // Store ROI
      this.rois.push(this.currentROI);

      // Dispatch ROI complete event
      this.dispatchROICompleteEvent(this.currentROI);
    }

    // Clear freehand path
    this.freehandPath = [];

    // Redraw with solid outline
    this.redraw();
  }

  /**
   * Handle mouse leave event.
   *
   * @param {MouseEvent} event
   * @private
   */
  handleMouseLeave(event) {
    if (this.isDrawing && this.currentTool === 'freehand') {
      // Complete the freehand drawing
      this.handleMouseUp(event);
    }
  }

  /**
   * Get canvas coordinates from mouse event.
   *
   * @param {MouseEvent} event
   * @returns {Object} Canvas point {x, y}
   * @private
   */
  getCanvasPoint(event) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: event.clientX - rect.left,
      y: event.clientY - rect.top
    };
  }

  /**
   * Convert canvas coordinates to volume voxel coordinates.
   *
   * @param {Object} canvasPoint - Canvas coordinates {x, y}
   * @returns {Object} Volume coordinates {x, y}
   * @private
   */
  canvasToVolume(canvasPoint) {
    const voxelX = Math.floor(
      (canvasPoint.x - this.transform.offsetX) / this.transform.scaleX
    );
    const voxelY = Math.floor(
      (canvasPoint.y - this.transform.offsetY) / this.transform.scaleY
    );

    return {
      x: Math.max(0, Math.min(this.transform.volumeWidth - 1, voxelX)),
      y: Math.max(0, Math.min(this.transform.volumeHeight - 1, voxelY))
    };
  }

  /**
   * Convert volume voxel coordinates to canvas coordinates.
   *
   * @param {Object} volumePoint - Volume coordinates {x, y}
   * @returns {Object} Canvas coordinates {x, y}
   * @private
   */
  volumeToCanvas(volumePoint) {
    return {
      x: volumePoint.x * this.transform.scaleX + this.transform.offsetX,
      y: volumePoint.y * this.transform.scaleY + this.transform.offsetY
    };
  }

  /**
   * Get ROI bounds in volume coordinates for rectangle/ellipse.
   *
   * @returns {Object|null} Bounds {z, y_start, y_end, x_start, x_end}
   */
  getROIBounds() {
    if (this.rois.length === 0) return null;

    const lastROI = this.rois[this.rois.length - 1];

    if (lastROI.tool === 'freehand') {
      console.warn('[ROIEditor] Use getROIMask() for freehand ROIs');
      return null;
    }

    const start = this.canvasToVolume(lastROI.startPoint);
    const end = this.canvasToVolume(lastROI.endPoint);

    return {
      z: lastROI.slice,
      y_start: Math.min(start.y, end.y),
      y_end: Math.max(start.y, end.y),
      x_start: Math.min(start.x, end.x),
      x_end: Math.max(start.x, end.x)
    };
  }

  /**
   * Get ROI mask as binary array for freehand drawing.
   *
   * @returns {Object|null} Mask data {mask, width, height, slice}
   */
  getROIMask() {
    if (this.rois.length === 0) return null;

    const lastROI = this.rois[this.rois.length - 1];

    if (lastROI.tool !== 'freehand') {
      console.warn('[ROIEditor] Use getROIBounds() for rectangle/ellipse ROIs');
      return null;
    }

    // Create binary mask
    const width = this.transform.volumeWidth;
    const height = this.transform.volumeHeight;
    const mask = new Uint8Array(width * height);

    // Convert path to volume coordinates
    const volumePath = lastROI.path.map(p => this.canvasToVolume(p));

    // Fill polygon using scanline algorithm
    this.fillPolygon(mask, width, height, volumePath);

    return {
      mask: Array.from(mask),
      width,
      height,
      slice: lastROI.slice
    };
  }

  /**
   * Fill polygon in binary mask using scanline algorithm.
   *
   * @param {Uint8Array} mask - Binary mask array
   * @param {number} width - Mask width
   * @param {number} height - Mask height
   * @param {Array<Object>} path - Polygon path in volume coordinates
   * @private
   */
  fillPolygon(mask, width, height, path) {
    if (path.length < 3) return;

    // For each scanline
    for (let y = 0; y < height; y++) {
      const intersections = [];

      // Find intersections with polygon edges
      for (let i = 0; i < path.length - 1; i++) {
        const p1 = path[i];
        const p2 = path[i + 1];

        if ((p1.y <= y && p2.y > y) || (p2.y <= y && p1.y > y)) {
          // Edge crosses scanline
          const x = p1.x + (y - p1.y) * (p2.x - p1.x) / (p2.y - p1.y);
          intersections.push(Math.floor(x));
        }
      }

      // Sort intersections
      intersections.sort((a, b) => a - b);

      // Fill between pairs of intersections
      for (let i = 0; i < intersections.length - 1; i += 2) {
        const xStart = Math.max(0, intersections[i]);
        const xEnd = Math.min(width - 1, intersections[i + 1]);

        for (let x = xStart; x <= xEnd; x++) {
          mask[y * width + x] = 1;
        }
      }
    }
  }

  /**
   * Draw overlay for accepted mask regions.
   *
   * @param {Array|Uint8Array} maskData - Binary mask data
   * @param {string} color - Overlay color (hex)
   * @param {number} opacity - Opacity (0-1)
   */
  drawOverlay(maskData, color = this.acceptedColor, opacity = this.overlayOpacity) {
    if (!maskData || maskData.length === 0) {
      console.warn('[ROIEditor] No mask data provided');
      return;
    }

    this.maskOverlays.push({
      mask: maskData,
      color,
      opacity,
      slice: this.currentSlice
    });

    this.redraw();

    console.log('[ROIEditor] Overlay drawn');
  }

  /**
   * Clear current ROI drawing.
   */
  clearROI() {
    if (this.rois.length > 0) {
      this.rois.pop();
      this.redraw();
      console.log('[ROIEditor] Current ROI cleared');
    }
  }

  /**
   * Undo last ROI.
   */
  undoLastROI() {
    this.clearROI();
  }

  /**
   * Clear all ROIs.
   */
  clearAllROIs() {
    this.rois = [];
    this.currentROI = null;
    this.redraw();
    console.log('[ROIEditor] All ROIs cleared');
  }

  /**
   * Clear all mask overlays.
   */
  clearOverlays() {
    this.maskOverlays = [];
    this.redraw();
    console.log('[ROIEditor] All overlays cleared');
  }

  /**
   * Set current slice index.
   *
   * @param {number} sliceIndex - Slice index
   */
  setSlice(sliceIndex) {
    this.currentSlice = sliceIndex;

    // Filter overlays for current slice
    this.redraw();

    console.log(`[ROIEditor] Slice set to: ${sliceIndex}`);
  }

  /**
   * Update coordinate transformation parameters.
   *
   * @param {Object} transform - Transform parameters
   * @param {number} [transform.scaleX] - X scale factor
   * @param {number} [transform.scaleY] - Y scale factor
   * @param {number} [transform.offsetX] - X offset
   * @param {number} [transform.offsetY] - Y offset
   */
  updateTransform(transform) {
    Object.assign(this.transform, transform);
    this.redraw();
  }

  /**
   * Redraw the entire canvas.
   *
   * @private
   */
  redraw() {
    if (!this.ctx || !this.canvas) return;

    // Clear canvas
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // Draw mask overlays for current slice
    this.maskOverlays.forEach(overlay => {
      if (overlay.slice === this.currentSlice) {
        this.drawMaskOverlay(overlay);
      }
    });

    // Draw confirmed ROIs
    this.rois.forEach(roi => {
      if (roi.slice === this.currentSlice) {
        this.drawROI(roi, true);
      }
    });

    // Draw current ROI being drawn
    if (this.isDrawing && this.currentROI) {
      this.drawROI(this.currentROI, false);
    }
  }

  /**
   * Draw a single ROI on the canvas.
   *
   * @param {Object} roi - ROI object
   * @param {boolean} confirmed - Whether ROI is confirmed
   * @private
   */
  drawROI(roi, confirmed) {
    if (!this.ctx) return;

    this.ctx.save();

    this.ctx.strokeStyle = this.drawColor;
    this.ctx.lineWidth = 2;
    this.ctx.setLineDash(confirmed ? [] : [5, 5]);

    if (roi.tool === 'rectangle') {
      this.drawRectangle(roi.startPoint, roi.endPoint || this.currentPoint);
    } else if (roi.tool === 'ellipse') {
      this.drawEllipse(roi.startPoint, roi.endPoint || this.currentPoint);
    } else if (roi.tool === 'freehand') {
      const path = roi.path || this.freehandPath;
      this.drawFreehand(path);
    }

    this.ctx.restore();
  }

  /**
   * Draw a rectangle.
   *
   * @param {Object} start - Start point
   * @param {Object} end - End point
   * @private
   */
  drawRectangle(start, end) {
    const width = end.x - start.x;
    const height = end.y - start.y;

    this.ctx.strokeRect(start.x, start.y, width, height);
  }

  /**
   * Draw an ellipse.
   *
   * @param {Object} start - Start point (bounding box)
   * @param {Object} end - End point (bounding box)
   * @private
   */
  drawEllipse(start, end) {
    const centerX = (start.x + end.x) / 2;
    const centerY = (start.y + end.y) / 2;
    const radiusX = Math.abs(end.x - start.x) / 2;
    const radiusY = Math.abs(end.y - start.y) / 2;

    this.ctx.beginPath();
    this.ctx.ellipse(centerX, centerY, radiusX, radiusY, 0, 0, 2 * Math.PI);
    this.ctx.stroke();
  }

  /**
   * Draw a freehand path.
   *
   * @param {Array<Object>} path - Array of points
   * @private
   */
  drawFreehand(path) {
    if (path.length < 2) return;

    this.ctx.beginPath();
    this.ctx.moveTo(path[0].x, path[0].y);

    for (let i = 1; i < path.length; i++) {
      this.ctx.lineTo(path[i].x, path[i].y);
    }

    // Close path if drawing is complete
    if (!this.isDrawing && path.length > 2) {
      this.ctx.closePath();
    }

    this.ctx.stroke();
  }

  /**
   * Draw a mask overlay.
   *
   * @param {Object} overlay - Overlay object
   * @private
   */
  drawMaskOverlay(overlay) {
    if (!this.ctx) return;

    const { mask, color, opacity } = overlay;

    // Parse color
    const rgb = this.hexToRgb(color);

    if (!rgb) return;

    // Create image data for overlay
    const width = this.transform.volumeWidth;
    const height = this.transform.volumeHeight;

    this.ctx.save();
    this.ctx.globalAlpha = opacity;

    // Draw each mask voxel
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const index = y * width + x;

        if (mask[index] > 0) {
          const canvasPoint = this.volumeToCanvas({ x, y });

          this.ctx.fillStyle = color;
          this.ctx.fillRect(
            canvasPoint.x,
            canvasPoint.y,
            this.transform.scaleX,
            this.transform.scaleY
          );
        }
      }
    }

    this.ctx.restore();
  }

  /**
   * Convert hex color to RGB.
   *
   * @param {string} hex - Hex color string
   * @returns {Object|null} RGB object {r, g, b}
   * @private
   */
  hexToRgb(hex) {
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return result ? {
      r: parseInt(result[1], 16),
      g: parseInt(result[2], 16),
      b: parseInt(result[3], 16)
    } : null;
  }

  /**
   * Dispatch ROI complete event.
   *
   * @param {Object} roi - Completed ROI
   * @private
   */
  dispatchROICompleteEvent(roi) {
    const event = new CustomEvent('rite-now:roi-complete', {
      detail: {
        roi,
        bounds: roi.tool !== 'freehand' ? this.getROIBounds() : null,
        mask: roi.tool === 'freehand' ? this.getROIMask() : null
      },
      bubbles: true
    });

    document.dispatchEvent(event);

    console.log('[ROIEditor] ROI complete event dispatched');
  }

  /**
   * Resize canvas to match container.
   */
  resize() {
    if (!this.canvas || !this.container) return;

    const rect = this.container.getBoundingClientRect();

    this.canvas.width = rect.width;
    this.canvas.height = rect.height;

    // Update transform scale
    this.transform.scaleX = rect.width / this.transform.volumeWidth;
    this.transform.scaleY = rect.height / this.transform.volumeHeight;

    this.redraw();
  }

  /**
   * Get all ROIs.
   *
   * @returns {Array<Object>} Array of ROI objects
   */
  getAllROIs() {
    return [...this.rois];
  }

  /**
   * Get ROIs for a specific slice.
   *
   * @param {number} sliceIndex - Slice index
   * @returns {Array<Object>} Array of ROI objects
   */
  getROIsForSlice(sliceIndex) {
    return this.rois.filter(roi => roi.slice === sliceIndex);
  }

  /**
   * Clean up and destroy the editor.
   */
  destroy() {
    if (this.canvas) {
      this.canvas.removeEventListener('mousedown', this.handleMouseDown);
      this.canvas.removeEventListener('mousemove', this.handleMouseMove);
      this.canvas.removeEventListener('mouseup', this.handleMouseUp);
      this.canvas.removeEventListener('mouseleave', this.handleMouseLeave);
    }

    this.clearAllROIs();
    this.clearOverlays();

    this.canvas = null;
    this.ctx = null;
    this.container = null;
    this.initialized = false;

    console.log('[ROIEditor] Destroyed');
  }
}

// Export for global use
if (typeof window !== 'undefined') {
  window.ROIEditor = ROIEditor;
}

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
  module.exports = ROIEditor;
}
