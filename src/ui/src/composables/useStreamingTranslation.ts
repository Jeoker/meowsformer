/**
 * Meowsformer â€” useStreamingTranslation Composable
 * ===================================================
 * Manages WebSocket connection lifecycle, microphone audio capture,
 * 16 kHz PCM resampling, and progressive result handling for real-time
 * cat-sound translation over `/ws/translate`.
 */

import { ref, shallowRef, onUnmounted } from "vue";
import type { WSServerMessage, TaggedSampleInfo } from "../types/api";

// â”€â”€ State types â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

export type StreamingState =
  | "idle"
  | "connecting"
  | "connected"
  | "recording"
  | "processing"
  | "result"
  | "error";

export interface StreamingResult {
  transcription: string;
  selectedSample: TaggedSampleInfo | null;
  audioBase64: string | null;
  reasoning: string;
}

// â”€â”€ Configuration â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

const SAMPLE_RATE = 16000;
const WS_CONNECT_TIMEOUT_MS = 25_000;

/**
 * Browsers often ignore AudioContext({ sampleRate: 16000 }) and run at 44100/48000 Hz.
 * The backend expects 16 kHz PCM; without resampling, Whisper receives wrong-speed
 * audio and produces degraded or hallucinated transcripts.
 */
function resampleFloat32Linear(
  input: Float32Array,
  sampleRateIn: number,
  sampleRateOut: number,
): Float32Array {
  if (sampleRateIn === sampleRateOut) {
    return input;
  }
  const ratio = sampleRateIn / sampleRateOut;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const i0 = Math.floor(srcPos);
    const frac = srcPos - i0;
    const a = input[i0] ?? 0;
    const b = input[i0 + 1] ?? a;
    out[i] = a + frac * (b - a);
  }
  return out;
}

function getWsUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/translate`;
}

// â”€â”€ Composable â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

export function useStreamingTranslation() {
  const ws = shallowRef<WebSocket | null>(null);
  const mediaStream = shallowRef<MediaStream | null>(null);
  const mediaSource = shallowRef<MediaStreamAudioSourceNode | null>(null);
  const processor = shallowRef<ScriptProcessorNode | null>(null);
  const silentGain = shallowRef<GainNode | null>(null);
  const audioCtx = shallowRef<AudioContext | null>(null);

  const state = ref<StreamingState>("idle");
  const partialText = ref("");
  const preview = ref<{ emotion: string; intent: string } | null>(null);
  const result = ref<StreamingResult | null>(null);
  const error = ref<string | null>(null);

  let pendingConnect: Promise<void> | null = null;
  let rejectPendingConnect: ((reason: Error) => void) | null = null;
  let connectTimeoutId: number | null = null;
  let captureAttemptId = 0;

  function clearConnectTimeout() {
    if (connectTimeoutId !== null) {
      window.clearTimeout(connectTimeoutId);
      connectTimeoutId = null;
    }
  }

  function detachSocketHandlers(socket: WebSocket) {
    socket.onopen = null;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
  }

  function sendConfig(socket: WebSocket, breedPreference?: string) {
    if (socket.readyState !== WebSocket.OPEN) return;
    socket.send(
      JSON.stringify({
        type: "config",
        breed_preference: breedPreference?.trim() || null,
      }),
    );
  }

  // â”€â”€ WebSocket message handler â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  function handleMessage(socket: WebSocket, event: MessageEvent) {
    if (ws.value !== socket) return;

    try {
      const msg: WSServerMessage = JSON.parse(event.data);

      switch (msg.type) {
        case "transcription":
          partialText.value = msg.text;
          if (msg.is_final) {
            state.value = "processing";
          }
          break;

        case "analysis_preview":
          preview.value = { emotion: msg.emotion, intent: msg.intent };
          break;

        case "result":
          result.value = {
            transcription: msg.transcription,
            selectedSample: msg.selected_category,
            audioBase64: msg.audio_base64,
            reasoning: msg.reasoning,
          };
          error.value = null;
          state.value = "result";
          break;

        case "error":
          if (msg.code === "buffer_limit_reached") {
            if (state.value === "recording") {
              // Automatically stop capture and translate the bounded 60s utterance
              stopRecording();
            }
            break;
          }
          error.value = msg.detail;
          if (state.value === "recording") {
            cleanupAudioCapture();
          }
          state.value = "error";
          break;
      }
    } catch (e) {
      console.error("Failed to parse WS message:", e);
    }
  }

  // â”€â”€ Audio capture teardown â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  /** Stop mic tracks and tear down Web Audio nodes without sending WS frames. */
  function cleanupAudioCapture() {
    if (processor.value) {
      processor.value.onaudioprocess = null;
      try {
        processor.value.disconnect();
      } catch {
        // Ignore already-disconnected node errors
      }
      processor.value = null;
    }
    if (mediaSource.value) {
      try {
        mediaSource.value.disconnect();
      } catch {
        // Ignore already-disconnected node errors
      }
      mediaSource.value = null;
    }
    if (silentGain.value) {
      try {
        silentGain.value.disconnect();
      } catch {
        // Ignore already-disconnected node errors
      }
      silentGain.value = null;
    }
    if (mediaStream.value) {
      mediaStream.value.getTracks().forEach((track) => track.stop());
      mediaStream.value = null;
    }
    if (audioCtx.value) {
      const ctx = audioCtx.value;
      audioCtx.value = null;
      if (ctx.state !== "closed") {
        void ctx.close().catch(() => {});
      }
    }
  }

  // â”€â”€ Connect â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  function connect(breedPreference?: string): Promise<void> {
    if (ws.value?.readyState === WebSocket.OPEN) {
      error.value = null;
      sendConfig(ws.value, breedPreference);
      return Promise.resolve();
    }
    if (pendingConnect) {
      return pendingConnect;
    }

    state.value = "connecting";
    error.value = null;

    const socket = new WebSocket(getWsUrl());
    ws.value = socket;

    socket.onmessage = (event) => handleMessage(socket, event);

    let cancelConnect: ((reason: Error) => void) | null = null;

    const connectPromise = new Promise<void>((resolve, reject) => {
      let settled = false;

      const settleResolve = () => {
        if (!settled) {
          settled = true;
          resolve();
        }
      };

      const settleReject = (err: Error) => {
        if (!settled) {
          settled = true;
          reject(err);
        }
      };

      cancelConnect = settleReject;
      rejectPendingConnect = settleReject;

      connectTimeoutId = window.setTimeout(() => {
        if (ws.value !== socket) return;
        clearConnectTimeout();
        error.value = "WebSocket connection timed out. Please try again.";
        state.value = "error";
        detachSocketHandlers(socket);
        ws.value = null;
        socket.close();
        settleReject(new Error("WebSocket connection timed out"));
      }, WS_CONNECT_TIMEOUT_MS);

      socket.onopen = () => {
        if (ws.value !== socket) {
          socket.close();
          settleReject(new Error("WebSocket connection superseded"));
          return;
        }
        clearConnectTimeout();
        state.value = "connected";
        sendConfig(socket, breedPreference);
        settleResolve();
      };

      socket.onerror = () => {
        if (ws.value !== socket) return;
        clearConnectTimeout();
        cleanupAudioCapture();
        error.value = "WebSocket connection error. Please try again.";
        state.value = "error";
        settleReject(new Error("WebSocket connection error"));
      };

      socket.onclose = () => {
        if (ws.value !== socket) return;
        clearConnectTimeout();
        const prevState = state.value;
        ws.value = null;

        if (prevState === "recording") {
          cleanupAudioCapture();
          error.value = "Connection closed while recording. Please try again.";
          state.value = "error";
        } else if (prevState === "processing") {
          error.value = "Connection closed before a result was received. Please try again.";
          state.value = "error";
        } else if (prevState !== "error" && prevState !== "result") {
          state.value = "idle";
        }

        settleReject(new Error("WebSocket closed before connecting"));
      };
    }).finally(() => {
      if (pendingConnect === connectPromise) {
        pendingConnect = null;
      }
      if (rejectPendingConnect === cancelConnect) {
        rejectPendingConnect = null;
      }
    });

    pendingConnect = connectPromise;
    return connectPromise;
  }

  // â”€â”€ Start Recording â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  async function startRecording() {
    const socket = ws.value;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      error.value = "WebSocket not connected";
      state.value = "error";
      return;
    }

    if (state.value === "recording") {
      return;
    }

    cleanupAudioCapture();
    const attemptId = ++captureAttemptId;

    if (!navigator.mediaDevices?.getUserMedia) {
      error.value = "Microphone capture is not supported in this browser.";
      state.value = "error";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: SAMPLE_RATE,
        },
      });

      // Abort if reset/disconnect or a newer capture started while waiting for permission
      if (
        attemptId !== captureAttemptId ||
        ws.value !== socket ||
        socket.readyState !== WebSocket.OPEN
      ) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      mediaStream.value = stream;

      const context = new AudioContext({ sampleRate: SAMPLE_RATE });
      audioCtx.value = context;
      await context.resume();

      if (
        attemptId !== captureAttemptId ||
        ws.value !== socket ||
        socket.readyState !== WebSocket.OPEN
      ) {
        cleanupAudioCapture();
        return;
      }

      const source = context.createMediaStreamSource(stream);
      mediaSource.value = source;

      // Buffer size 4096 at 16 kHz â‰ˆ 256 ms
      const proc = context.createScriptProcessor(4096, 1, 1);
      processor.value = proc;

      // Keep ScriptProcessor active without feeding mic audio back to speakers
      const gain = context.createGain();
      gain.gain.value = 0;
      silentGain.value = gain;

      proc.onaudioprocess = (e) => {
        if (ws.value !== socket || socket.readyState !== WebSocket.OPEN) return;

        const raw = e.inputBuffer.getChannelData(0);
        const inRate = e.inputBuffer.sampleRate;
        const float32 =
          inRate === SAMPLE_RATE
            ? raw
            : resampleFloat32Linear(raw, inRate, SAMPLE_RATE);

        const int16 = new Int16Array(float32.length);
        for (let i = 0; i < float32.length; i++) {
          const s = Math.max(-1, Math.min(1, float32[i]));
          int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        socket.send(int16.buffer);
      };

      source.connect(proc);
      proc.connect(gain);
      gain.connect(context.destination);

      state.value = "recording";
      partialText.value = "";
      preview.value = null;
      result.value = null;
      error.value = null;
    } catch (e) {
      cleanupAudioCapture();
      if (attemptId === captureAttemptId) {
        const message = e instanceof Error ? e.message : String(e);
        error.value = `Microphone access failed: ${message}`;
        state.value = "error";
      }
    }
  }

  // â”€â”€ Stop Recording â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  function stopRecording() {
    captureAttemptId++;
    cleanupAudioCapture();

    const socket = ws.value;
    if (socket && socket.readyState === WebSocket.OPEN) {
      error.value = null;
      socket.send(JSON.stringify({ type: "stop" }));
      state.value = "processing";
    } else if (state.value === "recording") {
      error.value = "Connection lost before recording could be sent.";
      state.value = "error";
    }
  }

  // â”€â”€ Disconnect â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  function disconnect() {
    captureAttemptId++;
    clearConnectTimeout();
    cleanupAudioCapture();

    const cancelPending = rejectPendingConnect;
    pendingConnect = null;
    rejectPendingConnect = null;

    const socket = ws.value;
    ws.value = null;
    if (socket) {
      detachSocketHandlers(socket);
      if (
        socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING
      ) {
        socket.close();
      }
    }
    state.value = "idle";

    if (cancelPending) {
      cancelPending(new Error("WebSocket disconnected while connecting"));
    }
  }

  // â”€â”€ Reset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  function reset() {
    disconnect();
    partialText.value = "";
    preview.value = null;
    result.value = null;
    error.value = null;
    state.value = "idle";
  }

  // â”€â”€ Cleanup on unmount â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

  onUnmounted(() => {
    disconnect();
  });

  return {
    state,
    partialText,
    preview,
    result,
    error,
    connect,
    startRecording,
    stopRecording,
    disconnect,
    reset,
  };
}
