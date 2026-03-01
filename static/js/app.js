/**
 * app.js - Main Application Controller for RITE-NOW
 *
 * Central application logic using Alpine.js for reactive state management
 * and HTMX integration. Coordinates all viewers, progress tracking, and
 * pipeline stage management.
 *
 * @module App
 */

/**
 * Initialize the RITE-NOW application.
 * Sets up Alpine.js stores, viewer instances, and global event handlers.
 */
document.addEventListener('DOMContentLoaded', () => {
  console.log('[App] Initializing RITE-NOW application');

  // Initialize Alpine.js global store
  if (typeof Alpine !== 'undefined') {
    initializeAlpineStore();
  } else {
    console.error('[App] Alpine.js not loaded');
  }

  // Initialize viewer instances
  initializeViewers();

  // Set up HTMX event listeners
  setupHTMXListeners();

  // Set up keyboard shortcuts
  setupKeyboardShortcuts();

  // Set up window resize handler
  setupResizeHandler();

  console.log('[App] Application initialized');
});

/**
 * Initialize Alpine.js reactive store for global application state.
 */
function initializeAlpineStore() {
  Alpine.store('app', {
    // Current pipeline stage (1-6)
    currentStage: 1,

    // Current study ID
    currentStudyId: null,

    // Selected imaging phase
    selectedPhase: 'arterial',

    // Available phases for current study
    availablePhases: ['pre', 'arterial', 'venous', 'delayed'],

    // Viewer mode: '2d' or '3d'
    viewerMode: '2d',

    // Processing state
    isProcessing: false,

    // Current job ID for progress tracking
    currentJobId: null,

    // GPU status information
    gpuStatus: {
      available: true,
      name: 'Unknown',
      memory: { total: 0, used: 0, free: 0 },
      utilization: 0
    },

    // Application settings
    settings: {
      interpolationSpacing: 1.0,
      segmentationModel: 'totalsegmentator',
      registrationMethod: 'deformable',
      colormap: 'hot',
      autoSave: true,
      confirmDestructive: true
    },

    // Study metadata
    studyMetadata: null,

    // Slice navigation
    currentSliceIndex: 0,
    totalSlices: 0,

    // Stage completion status
    stageStatus: {
      1: false, // Load
      2: false, // Interpolate
      3: false, // Segment
      4: false, // Edit Mask
      5: false, // Register
      6: false  // Reconstruct
    },

    /**
     * Load a DICOM study from path.
     *
     * @param {string} path - Study directory path
     * @returns {Promise<void>}
     */
    async loadStudy(path) {
      console.log(`[App] Loading study: ${path}`);

      this.isProcessing = true;

      try {
        const response = await fetch('/api/study/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path })
        });

        if (!response.ok) {
          throw new Error(`Failed to load study: ${response.statusText}`);
        }

        const data = await response.json();

        this.currentStudyId = data.study_id;
        this.studyMetadata = data.metadata;
        this.availablePhases = data.phases || ['pre', 'arterial', 'venous', 'delayed'];
        this.totalSlices = data.slice_count || 0;

        // Mark stage 1 complete
        this.stageStatus[1] = true;
        this.currentStage = 2;

        // Initialize 2D viewer with first phase
        if (this.availablePhases.length > 0) {
          this.selectedPhase = this.availablePhases[0];
          await this.loadViewerData();
        }

        // Dispatch event
        this.dispatchEvent('study-loaded', { studyId: this.currentStudyId });

        console.log('[App] Study loaded successfully:', this.currentStudyId);

      } catch (error) {
        console.error('[App] Failed to load study:', error);
        this.showError('Failed to load study: ' + error.message);
      } finally {
        this.isProcessing = false;
      }
    },

    /**
     * Switch to a different pipeline stage.
     *
     * @param {number} stage - Stage number (1-6)
     */
    async switchStage(stage) {
      if (stage < 1 || stage > 6) {
        console.warn(`[App] Invalid stage: ${stage}`);
        return;
      }

      // Check if previous stages are complete
      if (stage > 1 && !this.stageStatus[stage - 1]) {
        this.showWarning(`Please complete Stage ${stage - 1} first`);
        return;
      }

      console.log(`[App] Switching to stage ${stage}`);

      this.currentStage = stage;

      // Load appropriate control panel via HTMX
      const stageNames = {
        1: 'load',
        2: 'interpolate',
        3: 'segment',
        4: 'edit',
        5: 'register',
        6: 'reconstruct'
      };
      const stageName = stageNames[stage] || 'load';
      const controlPanel = document.getElementById('control-panel');
      if (controlPanel && typeof htmx !== 'undefined') {
        htmx.ajax('GET', `/api/controls/${stageName}`, {
          target: '#control-panel',
          swap: 'innerHTML'
        });
      }

      // Dispatch event
      this.dispatchEvent('stage-changed', { stage });
    },

    /**
     * Switch to a different imaging phase.
     *
     * @param {string} phase - Phase name
     */
    async switchPhase(phase) {
      if (!this.availablePhases.includes(phase)) {
        console.warn(`[App] Invalid phase: ${phase}`);
        return;
      }

      console.log(`[App] Switching to phase: ${phase}`);

      this.selectedPhase = phase;

      // Reload viewer with new phase
      await this.loadViewerData();

      // Dispatch event
      this.dispatchEvent('phase-changed', { phase });
    },

    /**
     * Switch between 2D and 3D viewer modes.
     *
     * @param {string} mode - '2d' or '3d'
     */
    switchViewer(mode) {
      if (mode !== '2d' && mode !== '3d') {
        console.warn(`[App] Invalid viewer mode: ${mode}`);
        return;
      }

      console.log(`[App] Switching to ${mode} viewer`);

      this.viewerMode = mode;

      // Show/hide appropriate viewer containers
      const viewer2dContainer = document.getElementById('viewer-2d-container');
      const viewer3dContainer = document.getElementById('viewer-3d-container');

      if (viewer2dContainer) {
        viewer2dContainer.style.display = mode === '2d' ? 'block' : 'none';
      }

      if (viewer3dContainer) {
        viewer3dContainer.style.display = mode === '3d' ? 'block' : 'none';
      }

      // Load viewer data
      if (mode === '3d' && window.viewer3d) {
        this.load3DScene();
      }

      // Dispatch event
      this.dispatchEvent('viewer-changed', { mode });
    },

    /**
     * Load data into active viewer.
     *
     * @private
     */
    async loadViewerData() {
      if (!this.currentStudyId) return;

      if (this.viewerMode === '2d' && window.viewer2d) {
        try {
          await window.viewer2d.loadSlice(
            this.currentStudyId,
            this.selectedPhase,
            this.currentSliceIndex
          );
        } catch (error) {
          console.error('[App] Failed to load 2D slice:', error);
          this.showError('Failed to load image slice');
        }
      } else if (this.viewerMode === '3d' && window.viewer3d) {
        await this.load3DScene();
      }
    },

    /**
     * Load 3D scene.
     *
     * @private
     */
    async load3DScene() {
      if (!this.currentStudyId || !window.viewer3d) return;

      try {
        await window.viewer3d.loadScene(
          this.currentStudyId,
          'volume',
          [] // No structures by default
        );
      } catch (error) {
        console.error('[App] Failed to load 3D scene:', error);
        this.showError('Failed to load 3D visualization');
      }
    },

    /**
     * Start processing for a pipeline stage.
     *
     * @param {number} stage - Stage number
     * @param {Object} params - Processing parameters
     * @returns {Promise<void>}
     */
    async startProcessing(stage, params = {}) {
      if (!this.currentStudyId) {
        this.showError('No study loaded');
        return;
      }

      console.log(`[App] Starting processing for stage ${stage}`, params);

      this.isProcessing = true;

      try {
        // Submit processing job
        const endpoint = this.getStageEndpoint(stage);
        const response = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            study_id: this.currentStudyId,
            ...params
          })
        });

        if (!response.ok) {
          throw new Error(`Processing request failed: ${response.statusText}`);
        }

        const data = await response.json();
        this.currentJobId = data.job_id;

        // Connect to progress WebSocket
        if (window.progressManager && this.currentJobId) {
          await window.progressManager.connect(this.currentJobId, {
            onComplete: (finalState) => {
              this.handleProcessingComplete(stage, finalState);
            },
            onError: (error) => {
              this.handleProcessingError(stage, error);
            }
          });
        }

        console.log(`[App] Processing started for stage ${stage}, job: ${this.currentJobId}`);

      } catch (error) {
        console.error('[App] Failed to start processing:', error);
        this.showError('Failed to start processing: ' + error.message);
        this.isProcessing = false;
      }
    },

    /**
     * Get API endpoint for a pipeline stage.
     *
     * @param {number} stage - Stage number
     * @returns {string} API endpoint
     * @private
     */
    getStageEndpoint(stage) {
      const endpoints = {
        1: '/api/study/load',
        2: '/api/study/interpolate',
        3: '/api/study/segment',
        4: '/api/study/edit-mask',
        5: '/api/study/register',
        6: '/api/study/{study_id}/reconstruct'
      };

      const url = endpoints[stage] || '/api/study/load';
      return url.replace('{study_id}', this.currentStudyId || '');
    },

    /**
     * Handle processing completion.
     *
     * @param {number} stage - Completed stage
     * @param {Object} finalState - Final progress state
     * @private
     */
    handleProcessingComplete(stage, finalState) {
      console.log(`[App] Stage ${stage} processing complete`, finalState);

      this.isProcessing = false;
      this.stageStatus[stage] = true;

      // Auto-advance to next stage
      if (stage < 6) {
        setTimeout(() => {
          this.switchStage(stage + 1);
        }, 1000);
      }

      // Reload viewer to show updated data
      this.loadViewerData();

      // Dispatch event
      this.dispatchEvent('processing-complete', { stage, finalState });

      this.showSuccess(`Stage ${stage} completed successfully`);
    },

    /**
     * Handle processing error.
     *
     * @param {number} stage - Failed stage
     * @param {Error} error - Error object
     * @private
     */
    handleProcessingError(stage, error) {
      console.error(`[App] Stage ${stage} processing error:`, error);

      this.isProcessing = false;

      this.showError(`Stage ${stage} failed: ${error.message}`);

      // Dispatch event
      this.dispatchEvent('processing-error', { stage, error: error.message });
    },

    /**
     * Export results in specified format.
     *
     * @param {string} format - Export format ('nifti', 'dicom', 'stl', 'obj')
     * @returns {Promise<void>}
     */
    async exportResults(format) {
      if (!this.currentStudyId) {
        this.showError('No study loaded');
        return;
      }

      console.log(`[App] Exporting results as ${format}`);

      try {
        const response = await fetch('/api/study/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            study_id: this.currentStudyId,
            format: format
          })
        });

        if (!response.ok) {
          throw new Error(`Export failed: ${response.statusText}`);
        }

        // Download file
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${this.currentStudyId}_export.${format}`;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);

        this.showSuccess(`Export completed: ${format}`);

      } catch (error) {
        console.error('[App] Export failed:', error);
        this.showError('Export failed: ' + error.message);
      }
    },

    /**
     * Update application settings.
     *
     * @param {string} key - Setting key
     * @param {*} value - Setting value
     * @returns {Promise<void>}
     */
    async updateSettings(key, value) {
      console.log(`[App] Updating setting: ${key} = ${value}`);

      this.settings[key] = value;

      // Persist to backend
      try {
        await fetch('/api/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            settings: { [key]: value }
          })
        });
      } catch (error) {
        console.error('[App] Failed to save settings:', error);
      }

      // Dispatch event
      this.dispatchEvent('settings-changed', { key, value });
    },

    /**
     * Fetch GPU status from backend.
     *
     * @returns {Promise<void>}
     */
    async fetchGPUStatus() {
      try {
        const response = await fetch('/api/gpu/status');

        if (response.ok) {
          const data = await response.json();
          this.gpuStatus = data;
        }
      } catch (error) {
        console.error('[App] Failed to fetch GPU status:', error);
      }
    },

    /**
     * Navigate to next slice.
     */
    nextSlice() {
      if (this.currentSliceIndex < this.totalSlices - 1) {
        this.currentSliceIndex++;

        if (window.viewer2d) {
          window.viewer2d.loadSlice(
            this.currentStudyId,
            this.selectedPhase,
            this.currentSliceIndex
          ).catch(error => {
            console.error('[App] Failed to load slice:', error);
          });
        }
      }
    },

    /**
     * Navigate to previous slice.
     */
    previousSlice() {
      if (this.currentSliceIndex > 0) {
        this.currentSliceIndex--;

        if (window.viewer2d) {
          window.viewer2d.loadSlice(
            this.currentStudyId,
            this.selectedPhase,
            this.currentSliceIndex
          ).catch(error => {
            console.error('[App] Failed to load slice:', error);
          });
        }
      }
    },

    /**
     * Take a snapshot of current view.
     */
    takeSnapshot() {
      let dataURL = null;

      if (this.viewerMode === '2d' && window.viewer2d) {
        // Capture 2D canvas
        const canvas = document.querySelector('#viewer-2d-canvas canvas');
        if (canvas) {
          dataURL = canvas.toDataURL('image/png');
        }
      } else if (this.viewerMode === '3d' && window.viewer3d) {
        // Capture 3D view
        dataURL = window.viewer3d.takeSnapshot();
      }

      if (dataURL) {
        // Download snapshot
        const a = document.createElement('a');
        a.href = dataURL;
        a.download = `snapshot_${Date.now()}.png`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);

        this.showSuccess('Snapshot saved');
      } else {
        this.showError('Failed to capture snapshot');
      }
    },

    /**
     * Show success notification.
     *
     * @param {string} message - Success message
     */
    showSuccess(message) {
      this.showNotification(message, 'success');
    },

    /**
     * Show error notification.
     *
     * @param {string} message - Error message
     */
    showError(message) {
      this.showNotification(message, 'error');
    },

    /**
     * Show warning notification.
     *
     * @param {string} message - Warning message
     */
    showWarning(message) {
      this.showNotification(message, 'warning');
    },

    /**
     * Show notification to user.
     *
     * @param {string} message - Notification message
     * @param {string} type - Notification type
     */
    showNotification(message, type = 'info') {
      // Dispatch event for notification system to handle
      this.dispatchEvent('notification', { message, type });

      // Also log to console
      const logMethod = type === 'error' ? 'error' : type === 'warning' ? 'warn' : 'log';
      console[logMethod](`[App] ${message}`);
    },

    /**
     * Dispatch custom DOM event.
     *
     * @param {string} eventName - Event name
     * @param {Object} detail - Event detail data
     */
    dispatchEvent(eventName, detail = {}) {
      const event = new CustomEvent(`rite-now:${eventName}`, {
        detail,
        bubbles: true
      });

      document.dispatchEvent(event);
    }
  });

  console.log('[App] Alpine.js store initialized');
}

/**
 * Initialize viewer instances (2D and 3D).
 */
function initializeViewers() {
  // Initialize 2D viewer
  if (typeof Viewer2D !== 'undefined') {
    const viewer2d = new Viewer2D();
    window.viewer2d = viewer2d;

    // Initialize when canvas is available
    const init2D = () => {
      const canvas = document.getElementById('viewer-2d-canvas');
      if (canvas) {
        viewer2d.init('viewer-2d-canvas').catch(error => {
          console.error('[App] Failed to initialize 2D viewer:', error);
        });

        // Set up slice change callback
        viewer2d.onSliceChange((info) => {
          if (Alpine.store('app')) {
            Alpine.store('app').currentSliceIndex = info.index;
            Alpine.store('app').totalSlices = info.total;
          }
        });
      }
    };

    // Try to initialize immediately or wait for DOM
    if (document.getElementById('viewer-2d-canvas')) {
      init2D();
    } else {
      setTimeout(init2D, 500);
    }

    console.log('[App] 2D viewer instance created');
  }

  // Initialize 3D viewer
  if (typeof Viewer3D !== 'undefined') {
    const viewer3d = new Viewer3D();
    window.viewer3d = viewer3d;

    // Initialize when container is available
    const init3D = () => {
      const container = document.getElementById('viewer-3d-container');
      if (container) {
        viewer3d.init('viewer-3d-container').catch(error => {
          console.error('[App] Failed to initialize 3D viewer:', error);
        });
      }
    };

    // Try to initialize immediately or wait for DOM
    if (document.getElementById('viewer-3d-container')) {
      init3D();
    } else {
      setTimeout(init3D, 500);
    }

    console.log('[App] 3D viewer instance created');
  }

  // Initialize ROI editor
  if (typeof ROIEditor !== 'undefined') {
    const roiEditor = new ROIEditor();
    window.roiEditor = roiEditor;

    // Initialize when canvas is available
    const initROI = () => {
      const canvas = document.getElementById('roi-editor-canvas');
      if (canvas) {
        roiEditor.init('roi-editor-canvas', {
          volumeWidth: 512,
          volumeHeight: 512
        });
      }
    };

    // Try to initialize immediately or wait for DOM
    if (document.getElementById('roi-editor-canvas')) {
      initROI();
    } else {
      setTimeout(initROI, 500);
    }

    console.log('[App] ROI editor instance created');
  }
}

/**
 * Set up HTMX event listeners for dynamic content updates.
 */
function setupHTMXListeners() {
  if (typeof htmx === 'undefined') {
    console.warn('[App] HTMX not loaded, skipping listeners');
    return;
  }

  // After HTMX swaps content, reinitialize components
  document.body.addEventListener('htmx:afterSwap', (event) => {
    console.log('[App] HTMX content swapped:', event.detail.target.id);

    // Reinitialize viewers if their containers were replaced
    if (event.detail.target.id === 'viewer-2d-container') {
      if (window.viewer2d) {
        window.viewer2d.destroy();
        window.viewer2d = new Viewer2D();
        window.viewer2d.init('viewer-2d-canvas').catch(error => {
          console.error('[App] Failed to reinitialize 2D viewer:', error);
        });
      }
    }

    if (event.detail.target.id === 'viewer-3d-container') {
      if (window.viewer3d) {
        window.viewer3d.destroy();
        window.viewer3d = new Viewer3D();
        window.viewer3d.init('viewer-3d-container').catch(error => {
          console.error('[App] Failed to reinitialize 3D viewer:', error);
        });
      }
    }

    // Reinitialize Alpine components
    if (typeof Alpine !== 'undefined') {
      Alpine.initTree(event.detail.target);
    }
  });

  // Before HTMX sends request, add auth or custom headers if needed
  document.body.addEventListener('htmx:configRequest', (event) => {
    // Can add custom headers here
    // event.detail.headers['X-Custom-Header'] = 'value';
  });

  // Handle HTMX errors
  document.body.addEventListener('htmx:responseError', (event) => {
    console.error('[App] HTMX request failed:', event.detail);

    if (Alpine.store('app')) {
      Alpine.store('app').showError('Request failed: ' + event.detail.error);
    }
  });

  console.log('[App] HTMX listeners configured');
}

/**
 * Set up keyboard shortcuts.
 */
function setupKeyboardShortcuts() {
  document.addEventListener('keydown', (event) => {
    const store = Alpine.store('app');
    if (!store) return;

    // Don't trigger shortcuts if user is typing in input
    if (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA') {
      return;
    }

    // Arrow keys: slice navigation
    if (event.key === 'ArrowUp' || event.key === 'ArrowRight') {
      event.preventDefault();
      store.nextSlice();
      return;
    }

    if (event.key === 'ArrowDown' || event.key === 'ArrowLeft') {
      event.preventDefault();
      store.previousSlice();
      return;
    }

    // Number keys: jump to stage
    if (event.key >= '1' && event.key <= '6' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      const stage = parseInt(event.key);
      store.switchStage(stage);
      return;
    }

    // Space: toggle 2D/3D
    if (event.key === ' ' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      const newMode = store.viewerMode === '2d' ? '3d' : '2d';
      store.switchViewer(newMode);
      return;
    }

    // Ctrl+S: take snapshot
    if ((event.ctrlKey || event.metaKey) && event.key === 's') {
      event.preventDefault();
      store.takeSnapshot();
      return;
    }

    // Ctrl+E: show export dialog
    if ((event.ctrlKey || event.metaKey) && event.key === 'e') {
      event.preventDefault();

      // Trigger export dialog (implementation depends on UI)
      const exportDialog = document.getElementById('export-dialog');
      if (exportDialog) {
        exportDialog.style.display = 'block';
      }
      return;
    }

    // Escape: close dialogs
    if (event.key === 'Escape') {
      const dialogs = document.querySelectorAll('.dialog, .modal');
      dialogs.forEach(dialog => {
        dialog.style.display = 'none';
      });
    }
  });

  console.log('[App] Keyboard shortcuts configured');
}

/**
 * Set up window resize handler.
 */
function setupResizeHandler() {
  let resizeTimeout;

  window.addEventListener('resize', () => {
    // Debounce resize events
    clearTimeout(resizeTimeout);

    resizeTimeout = setTimeout(() => {
      console.log('[App] Window resized, updating viewers');

      // Resize 2D viewer
      if (window.viewer2d && window.viewer2d.initialized) {
        // Cornerstone handles resize automatically
      }

      // Resize 3D viewer
      if (window.viewer3d && window.viewer3d.initialized) {
        window.viewer3d.resize();
      }

      // Resize ROI editor
      if (window.roiEditor && window.roiEditor.initialized) {
        window.roiEditor.resize();
      }
    }, 250);
  });

  console.log('[App] Resize handler configured');
}

/**
 * Utility: Format bytes to human-readable string.
 *
 * @param {number} bytes - Bytes
 * @param {number} decimals - Decimal places
 * @returns {string} Formatted string
 */
function formatBytes(bytes, decimals = 2) {
  if (bytes === 0) return '0 Bytes';

  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];

  const i = Math.floor(Math.log(bytes) / Math.log(k));

  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

/**
 * Utility: Format duration to human-readable string.
 *
 * @param {number} seconds - Duration in seconds
 * @returns {string} Formatted string
 */
function formatDuration(seconds) {
  if (seconds < 60) {
    return `${Math.round(seconds)}s`;
  } else if (seconds < 3600) {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `${minutes}m ${secs}s`;
  } else {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${hours}h ${minutes}m`;
  }
}

/**
 * Utility: Debounce function calls.
 *
 * @param {Function} func - Function to debounce
 * @param {number} wait - Wait time in ms
 * @returns {Function} Debounced function
 */
function debounce(func, wait) {
  let timeout;
  return function executedFunction(...args) {
    const later = () => {
      clearTimeout(timeout);
      func(...args);
    };
    clearTimeout(timeout);
    timeout = setTimeout(later, wait);
  };
}

/**
 * Utility: Throttle function calls.
 *
 * @param {Function} func - Function to throttle
 * @param {number} limit - Time limit in ms
 * @returns {Function} Throttled function
 */
function throttle(func, limit) {
  let inThrottle;
  return function executedFunction(...args) {
    if (!inThrottle) {
      func.apply(this, args);
      inThrottle = true;
      setTimeout(() => inThrottle = false, limit);
    }
  };
}

// Export utilities for global use
if (typeof window !== 'undefined') {
  window.RiteNowApp = {
    formatBytes,
    formatDuration,
    debounce,
    throttle
  };
}

// Set up periodic GPU status polling
if (typeof window !== 'undefined') {
  setInterval(() => {
    const store = Alpine.store('app');
    if (store) {
      store.fetchGPUStatus();
    }
  }, 30000); // Every 30 seconds
}

console.log('[App] app.js loaded');
