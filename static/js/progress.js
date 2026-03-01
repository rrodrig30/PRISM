/**
 * progress.js - WebSocket Progress Manager for RITE-NOW
 *
 * Manages real-time progress updates from backend processing tasks via WebSocket.
 * Integrates with HTMX for dynamic partial updates when pipeline stages complete.
 *
 * @module ProgressManager
 */

/**
 * Progress manager for handling WebSocket connections to backend processing jobs.
 * Supports multiple concurrent job connections with automatic reconnection.
 */
class ProgressManager {
  constructor() {
    /** @type {Map<string, WebSocket>} Active WebSocket connections by job ID */
    this.connections = new Map();

    /** @type {Map<string, number>} Reconnection attempt count by job ID */
    this.reconnectAttempts = new Map();

    /** @type {Map<string, number>} Reconnection timeout handles by job ID */
    this.reconnectTimeouts = new Map();

    /** @type {Map<string, Function>} Completion callbacks by job ID */
    this.onCompleteCallbacks = new Map();

    /** @type {Map<string, Function>} Error callbacks by job ID */
    this.onErrorCallbacks = new Map();

    /** @type {Map<string, Object>} Last received state by job ID */
    this.lastState = new Map();

    /** @type {number} Maximum reconnection attempts before giving up */
    this.maxReconnectAttempts = 8;

    /** @type {number} Base delay for exponential backoff (ms) */
    this.baseReconnectDelay = 1000;

    /** @type {number} Maximum reconnect delay (ms) */
    this.maxReconnectDelay = 30000;

    /** @type {number} WebSocket ping interval (ms) */
    this.pingInterval = 25000;

    /** @type {Map<string, number>} Ping interval handles by job ID */
    this.pingIntervals = new Map();

    console.log('[ProgressManager] Initialized');
  }

  /**
   * Connect to a progress WebSocket for a specific job.
   *
   * @param {string} jobId - Unique job identifier
   * @param {Object} options - Connection options
   * @param {Function} [options.onComplete] - Callback when job reaches 100%
   * @param {Function} [options.onError] - Callback for errors
   * @param {Function} [options.onProgress] - Callback for each progress update
   * @returns {Promise<void>} Resolves when connection is established
   */
  async connect(jobId, options = {}) {
    if (!jobId) {
      throw new Error('Job ID is required');
    }

    // Close existing connection if present
    if (this.connections.has(jobId)) {
      console.log(`[ProgressManager] Closing existing connection for job ${jobId}`);
      this.disconnect(jobId);
    }

    // Store callbacks
    if (options.onComplete) {
      this.onCompleteCallbacks.set(jobId, options.onComplete);
    }
    if (options.onError) {
      this.onErrorCallbacks.set(jobId, options.onError);
    }

    // Build WebSocket URL
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/ws/progress/${jobId}`;

    console.log(`[ProgressManager] Connecting to ${wsUrl}`);

    return new Promise((resolve, reject) => {
      try {
        const ws = new WebSocket(wsUrl);

        ws.addEventListener('open', () => {
          console.log(`[ProgressManager] Connected to job ${jobId}`);
          this.connections.set(jobId, ws);
          this.reconnectAttempts.set(jobId, 0);

          // Start keepalive ping
          this.startPing(jobId);

          resolve();
        });

        ws.addEventListener('message', (event) => {
          this.handleMessage(jobId, event.data, options.onProgress);
        });

        ws.addEventListener('close', (event) => {
          this.handleClose(jobId, event);
        });

        ws.addEventListener('error', (event) => {
          this.handleError(jobId, event);
          reject(new Error(`WebSocket connection failed for job ${jobId}`));
        });

      } catch (error) {
        console.error(`[ProgressManager] Failed to create WebSocket for job ${jobId}:`, error);
        reject(error);
      }
    });
  }

  /**
   * Handle incoming WebSocket message.
   *
   * @param {string} jobId - Job identifier
   * @param {string} data - Raw message data
   * @param {Function} [onProgress] - Optional progress callback
   * @private
   */
  handleMessage(jobId, data, onProgress) {
    try {
      const message = JSON.parse(data);

      // Validate message structure
      if (!message.hasOwnProperty('percent')) {
        console.warn(`[ProgressManager] Invalid message format for job ${jobId}:`, message);
        return;
      }

      const { stage, percent, message: statusMessage } = message;

      console.log(`[ProgressManager] Job ${jobId}: ${stage} - ${percent}% - ${statusMessage}`);

      // Store last state
      this.lastState.set(jobId, { stage, percent, message: statusMessage, timestamp: Date.now() });

      // Update UI elements with data-progress-job attribute
      this.updateProgressElements(jobId, stage, percent, statusMessage);

      // Dispatch custom event for HTMX integration
      this.dispatchProgressEvent(jobId, stage, percent, statusMessage);

      // Call custom progress callback
      if (onProgress && typeof onProgress === 'function') {
        onProgress({ stage, percent, message: statusMessage, jobId });
      }

      // Check for completion
      if (percent >= 100) {
        this.handleCompletion(jobId, { stage, percent, message: statusMessage });
      }

    } catch (error) {
      console.error(`[ProgressManager] Failed to parse message for job ${jobId}:`, error);
    }
  }

  /**
   * Update DOM elements displaying progress for this job.
   *
   * @param {string} jobId - Job identifier
   * @param {string} stage - Current pipeline stage
   * @param {number} percent - Completion percentage (0-100)
   * @param {string} message - Status message
   * @private
   */
  updateProgressElements(jobId, stage, percent, message) {
    // Find all elements with matching data-progress-job attribute
    const elements = document.querySelectorAll(`[data-progress-job="${jobId}"]`);

    elements.forEach(element => {
      // Update progress bar width
      const progressBar = element.querySelector('.progress-bar');
      if (progressBar) {
        progressBar.style.width = `${percent}%`;
        progressBar.setAttribute('aria-valuenow', percent);
      }

      // Update percentage text
      const percentText = element.querySelector('.progress-percent');
      if (percentText) {
        percentText.textContent = `${Math.round(percent)}%`;
      }

      // Update stage text
      const stageText = element.querySelector('.progress-stage');
      if (stageText) {
        stageText.textContent = stage || '';
      }

      // Update message text
      const messageText = element.querySelector('.progress-message');
      if (messageText) {
        messageText.textContent = message || '';
      }

      // Update data attributes for CSS styling
      element.setAttribute('data-progress-percent', percent);
      element.setAttribute('data-progress-stage', stage || '');
    });
  }

  /**
   * Dispatch custom DOM event for progress update.
   * HTMX can listen for these events to trigger partial refreshes.
   *
   * @param {string} jobId - Job identifier
   * @param {string} stage - Current pipeline stage
   * @param {number} percent - Completion percentage
   * @param {string} message - Status message
   * @private
   */
  dispatchProgressEvent(jobId, stage, percent, message) {
    const event = new CustomEvent('rite-now:progress', {
      detail: { jobId, stage, percent, message },
      bubbles: true
    });

    document.dispatchEvent(event);

    // Dispatch stage-specific event for HTMX triggers
    if (stage) {
      const stageEvent = new CustomEvent(`rite-now:stage:${stage}`, {
        detail: { jobId, percent, message },
        bubbles: true
      });
      document.dispatchEvent(stageEvent);
    }

    // Dispatch HTMX-compatible trigger event
    if (window.htmx) {
      window.htmx.trigger(document.body, 'progressUpdate', { jobId, stage, percent, message });
    }
  }

  /**
   * Handle job completion (percent >= 100).
   *
   * @param {string} jobId - Job identifier
   * @param {Object} finalState - Final progress state
   * @private
   */
  handleCompletion(jobId, finalState) {
    console.log(`[ProgressManager] Job ${jobId} completed:`, finalState);

    // Stop ping
    this.stopPing(jobId);

    // Dispatch completion event
    const event = new CustomEvent('rite-now:complete', {
      detail: { jobId, ...finalState },
      bubbles: true
    });
    document.dispatchEvent(event);

    // Dispatch HTMX trigger for stage completion
    if (window.htmx && finalState.stage) {
      window.htmx.trigger(document.body, `stage${finalState.stage}Complete`, { jobId });
    }

    // Call completion callback
    const callback = this.onCompleteCallbacks.get(jobId);
    if (callback && typeof callback === 'function') {
      callback(finalState);
    }

    // Clean disconnect after a short delay to ensure all messages processed
    setTimeout(() => {
      this.disconnect(jobId);
    }, 1000);
  }

  /**
   * Handle WebSocket close event.
   *
   * @param {string} jobId - Job identifier
   * @param {CloseEvent} event - WebSocket close event
   * @private
   */
  handleClose(jobId, event) {
    console.log(`[ProgressManager] Connection closed for job ${jobId} (code: ${event.code})`);

    this.stopPing(jobId);
    this.connections.delete(jobId);

    // Don't reconnect if close was clean (1000) or job completed
    if (event.code === 1000) {
      console.log(`[ProgressManager] Clean close for job ${jobId}, not reconnecting`);
      return;
    }

    const lastState = this.lastState.get(jobId);
    if (lastState && lastState.percent >= 100) {
      console.log(`[ProgressManager] Job ${jobId} already complete, not reconnecting`);
      return;
    }

    // Attempt reconnection with exponential backoff
    this.scheduleReconnect(jobId);
  }

  /**
   * Handle WebSocket error event.
   *
   * @param {string} jobId - Job identifier
   * @param {Event} event - WebSocket error event
   * @private
   */
  handleError(jobId, event) {
    console.error(`[ProgressManager] WebSocket error for job ${jobId}:`, event);

    const callback = this.onErrorCallbacks.get(jobId);
    if (callback && typeof callback === 'function') {
      callback(new Error(`WebSocket error for job ${jobId}`));
    }

    // Dispatch error event
    const errorEvent = new CustomEvent('rite-now:error', {
      detail: { jobId, error: 'WebSocket connection error' },
      bubbles: true
    });
    document.dispatchEvent(errorEvent);
  }

  /**
   * Schedule a reconnection attempt with exponential backoff.
   *
   * @param {string} jobId - Job identifier
   * @private
   */
  scheduleReconnect(jobId) {
    const attempts = this.reconnectAttempts.get(jobId) || 0;

    if (attempts >= this.maxReconnectAttempts) {
      console.error(`[ProgressManager] Max reconnection attempts reached for job ${jobId}`);

      const callback = this.onErrorCallbacks.get(jobId);
      if (callback) {
        callback(new Error('Maximum reconnection attempts exceeded'));
      }

      this.cleanup(jobId);
      return;
    }

    // Calculate exponential backoff delay with jitter
    const exponentialDelay = Math.min(
      this.baseReconnectDelay * Math.pow(2, attempts),
      this.maxReconnectDelay
    );
    const jitter = Math.random() * 1000;
    const delay = exponentialDelay + jitter;

    console.log(`[ProgressManager] Scheduling reconnect for job ${jobId} in ${Math.round(delay)}ms (attempt ${attempts + 1}/${this.maxReconnectAttempts})`);

    this.reconnectAttempts.set(jobId, attempts + 1);

    const timeoutId = setTimeout(() => {
      console.log(`[ProgressManager] Attempting reconnect for job ${jobId}...`);
      this.reconnectTimeouts.delete(jobId);

      // Restore callbacks from maps
      const callbacks = {
        onComplete: this.onCompleteCallbacks.get(jobId),
        onError: this.onErrorCallbacks.get(jobId)
      };

      this.connect(jobId, callbacks).catch(error => {
        console.error(`[ProgressManager] Reconnection failed for job ${jobId}:`, error);
      });
    }, delay);

    this.reconnectTimeouts.set(jobId, timeoutId);
  }

  /**
   * Start keepalive ping interval for a connection.
   *
   * @param {string} jobId - Job identifier
   * @private
   */
  startPing(jobId) {
    this.stopPing(jobId);

    const intervalId = setInterval(() => {
      const ws = this.connections.get(jobId);
      if (ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: 'ping' }));
        } catch (error) {
          console.error(`[ProgressManager] Failed to send ping for job ${jobId}:`, error);
        }
      }
    }, this.pingInterval);

    this.pingIntervals.set(jobId, intervalId);
  }

  /**
   * Stop keepalive ping interval for a connection.
   *
   * @param {string} jobId - Job identifier
   * @private
   */
  stopPing(jobId) {
    const intervalId = this.pingIntervals.get(jobId);
    if (intervalId) {
      clearInterval(intervalId);
      this.pingIntervals.delete(jobId);
    }
  }

  /**
   * Cleanly disconnect a WebSocket connection.
   *
   * @param {string} jobId - Job identifier
   */
  disconnect(jobId) {
    console.log(`[ProgressManager] Disconnecting job ${jobId}`);

    // Cancel any pending reconnect
    const timeoutId = this.reconnectTimeouts.get(jobId);
    if (timeoutId) {
      clearTimeout(timeoutId);
      this.reconnectTimeouts.delete(jobId);
    }

    // Stop ping
    this.stopPing(jobId);

    // Close WebSocket
    const ws = this.connections.get(jobId);
    if (ws) {
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close(1000, 'Client disconnect');
      }
      this.connections.delete(jobId);
    }

    this.cleanup(jobId);
  }

  /**
   * Clean up all resources for a job.
   *
   * @param {string} jobId - Job identifier
   * @private
   */
  cleanup(jobId) {
    this.reconnectAttempts.delete(jobId);
    this.onCompleteCallbacks.delete(jobId);
    this.onErrorCallbacks.delete(jobId);
    this.lastState.delete(jobId);
  }

  /**
   * Disconnect all active connections.
   */
  disconnectAll() {
    console.log('[ProgressManager] Disconnecting all connections');
    const jobIds = Array.from(this.connections.keys());
    jobIds.forEach(jobId => this.disconnect(jobId));
  }

  /**
   * Get current state for a job.
   *
   * @param {string} jobId - Job identifier
   * @returns {Object|null} Last known state or null
   */
  getState(jobId) {
    return this.lastState.get(jobId) || null;
  }

  /**
   * Check if a job connection is active.
   *
   * @param {string} jobId - Job identifier
   * @returns {boolean} True if connected
   */
  isConnected(jobId) {
    const ws = this.connections.get(jobId);
    return ws && ws.readyState === WebSocket.OPEN;
  }
}

// Create global instance
if (typeof window !== 'undefined') {
  window.progressManager = new ProgressManager();

  // Clean up on page unload
  window.addEventListener('beforeunload', () => {
    window.progressManager.disconnectAll();
  });

  console.log('[ProgressManager] Global instance created: window.progressManager');
}

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
  module.exports = ProgressManager;
}
