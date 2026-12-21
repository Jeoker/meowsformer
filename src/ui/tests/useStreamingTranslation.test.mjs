import test from "node:test";
import assert from "node:assert/strict";

import { useStreamingTranslation } from "../src/composables/useStreamingTranslation.ts";

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;

  /** @type {FakeWebSocket[]} */
  static instances = [];

  constructor(url) {
    this.url = url;
    this.readyState = FakeWebSocket.CONNECTING;
    this.onopen = null;
    this.onmessage = null;
    this.onerror = null;
    this.onclose = null;
    this.sent = [];
    this.closedCount = 0;
    FakeWebSocket.instances.push(this);
  }

  send(data) {
    this.sent.push(data);
  }

  close() {
    this.closedCount += 1;
    this.readyState = FakeWebSocket.CLOSED;
    if (typeof this.onclose === "function") {
      this.onclose({});
    }
  }

  simulateOpen() {
    this.readyState = FakeWebSocket.OPEN;
    if (typeof this.onopen === "function") {
      this.onopen({});
    }
  }

  simulateServerMessage(payload) {
    if (typeof this.onmessage === "function") {
      this.onmessage({ data: JSON.stringify(payload) });
    }
  }
}

class FakeAudioNode {
  constructor() {
    this.disconnected = false;
  }
  connect() {}
  disconnect() {
    this.disconnected = true;
  }
}

class FakeAudioContext {
  /** @type {FakeAudioContext[]} */
  static instances = [];

  constructor() {
    this.state = "running";
    this.closed = false;
    this.destination = new FakeAudioNode();
    FakeAudioContext.instances.push(this);
  }
  async resume() {}
  createMediaStreamSource() {
    return new FakeAudioNode();
  }
  createScriptProcessor() {
    const node = new FakeAudioNode();
    node.onaudioprocess = null;
    return node;
  }
  createGain() {
    const node = new FakeAudioNode();
    node.gain = { value: 1 };
    return node;
  }
  async close() {
    this.state = "closed";
    this.closed = true;
  }
}

function installBrowserGlobals() {
  const prevWindow = globalThis.window;
  const prevWebSocket = globalThis.WebSocket;
  const prevAudioContext = globalThis.AudioContext;
  const prevNavigatorDescriptor = Object.getOwnPropertyDescriptor(
    globalThis,
    "navigator",
  );

  FakeWebSocket.instances = [];
  FakeAudioContext.instances = [];
  const stoppedTracks = [];

  globalThis.window = {
    location: { protocol: "http:", host: "localhost:5173" },
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };
  globalThis.WebSocket = FakeWebSocket;
  globalThis.AudioContext = FakeAudioContext;
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        async getUserMedia() {
          const track = {
            stopped: false,
            stop() {
              this.stopped = true;
              stoppedTracks.push(this);
            },
          };
          return {
            getTracks() {
              return [track];
            },
          };
        },
      },
    },
  });

  return {
    stoppedTracks,
    restore() {
      globalThis.window = prevWindow;
      globalThis.WebSocket = prevWebSocket;
      globalThis.AudioContext = prevAudioContext;
      if (prevNavigatorDescriptor) {
        Object.defineProperty(globalThis, "navigator", prevNavigatorDescriptor);
      } else {
        delete globalThis.navigator;
      }
      FakeWebSocket.instances = [];
      FakeAudioContext.instances = [];
    },
  };
}

test("reset() during CONNECTING rejects pending connect and allows immediate reconnect", async () => {
  const env = installBrowserGlobals();
  try {
    const client = useStreamingTranslation();

    const firstAttempt = client.connect("Maine Coon");
    assert.equal(client.state.value, "connecting");
    assert.equal(FakeWebSocket.instances.length, 1);

    const firstSocket = FakeWebSocket.instances[0];
    client.reset();

    await assert.rejects(firstAttempt, /disconnected while connecting/i);
    assert.equal(firstSocket.closedCount, 1);
    assert.equal(firstSocket.onopen, null);
    assert.equal(firstSocket.onclose, null);
    assert.equal(client.state.value, "idle");
    assert.equal(client.error.value, null);

    // Reconnecting after reset must create a fresh WebSocket instead of reusing a dead promise
    const secondAttempt = client.connect("European Shorthair");
    assert.equal(FakeWebSocket.instances.length, 2);
    assert.notEqual(secondAttempt, firstAttempt);
    assert.equal(client.state.value, "connecting");

    const secondSocket = FakeWebSocket.instances[1];
    secondSocket.simulateOpen();
    await secondAttempt;

    assert.equal(client.state.value, "connected");
    assert.deepEqual(secondSocket.sent, [
      JSON.stringify({ type: "config", breed_preference: "European Shorthair" }),
    ]);

    client.disconnect();
  } finally {
    env.restore();
  }
});

test("disconnect() during CONNECTING followed synchronously by reconnect does not clobber new pendingConnect", async () => {
  const env = installBrowserGlobals();
  try {
    const client = useStreamingTranslation();

    const p1 = client.connect("Maine Coon");
    // Disconnect while CONNECTING, then reconnect in the same tick before p1.finally() runs
    client.disconnect();
    const p2 = client.connect("Maine Coon");

    assert.notEqual(p2, p1);
    assert.equal(FakeWebSocket.instances.length, 2);
    await assert.rejects(p1, /disconnected while connecting/i);

    // After p1's finally microtask has run, p2 must still be the active pendingConnect
    const p2Again = client.connect("Maine Coon");
    assert.equal(p2Again, p2);
    assert.equal(FakeWebSocket.instances.length, 2);

    FakeWebSocket.instances[1].simulateOpen();
    await p2;
    assert.equal(client.state.value, "connected");

    client.disconnect();
  } finally {
    env.restore();
  }
});

test("buffer_limit_reached during recording auto-stops and translates bounded utterance cleanly", async () => {
  const env = installBrowserGlobals();
  try {
    const client = useStreamingTranslation();

    const connecting = client.connect("Maine Coon");
    const socket = FakeWebSocket.instances[0];
    socket.simulateOpen();
    await connecting;

    await client.startRecording();
    assert.equal(client.state.value, "recording");

    // Backend notifies 60s PCM buffer limit reached
    socket.simulateServerMessage({
      type: "error",
      code: "buffer_limit_reached",
      detail: "Maximum recording length reached; stop recording to translate.",
    });

    // Client stops mic, sends {"type":"stop"}, and transitions to processing (not error)
    assert.equal(client.state.value, "processing");
    assert.equal(client.error.value, null);
    assert.equal(env.stoppedTracks.length, 1);
    assert.equal(FakeAudioContext.instances[0].closed, true);
    assert.deepEqual(socket.sent, [
      JSON.stringify({ type: "config", breed_preference: "Maine Coon" }),
      JSON.stringify({ type: "stop" }),
    ]);

    // Late duplicate buffer_limit_reached while already processing must not flip to error
    socket.simulateServerMessage({
      type: "error",
      code: "buffer_limit_reached",
      detail: "Maximum recording length reached; stop recording to translate.",
    });
    assert.equal(client.state.value, "processing");

    // Server returns final translation result
    socket.simulateServerMessage({
      type: "result",
      transcription: "bounded sixty second speech",
      selected_category: {
        sample_id: "cat_001",
        breed: "Maine Coon",
        context: "Food",
        tags: { emotion: ["hungry"] },
        match_score: 0.9,
        matched_tags: { emotion: ["hungry"] },
      },
      audio_base64: "AAAA",
      reasoning: "Matched bounded utterance.",
    });

    assert.equal(client.state.value, "result");
    assert.equal(client.result.value?.transcription, "bounded sixty second speech");

    // Next round reuses open socket and sends fresh config (which resets backend session)
    await client.connect("European Shorthair");
    assert.equal(
      socket.sent[socket.sent.length - 1],
      JSON.stringify({ type: "config", breed_preference: "European Shorthair" }),
    );

    client.disconnect();
  } finally {
    env.restore();
  }
});

test("non-limit server error during recording stops mic and retry sends config to reset backend session", async () => {
  const env = installBrowserGlobals();
  try {
    const client = useStreamingTranslation();

    const connecting = client.connect("Maine Coon");
    const socket = FakeWebSocket.instances[0];
    socket.simulateOpen();
    await connecting;

    await client.startRecording();
    assert.equal(client.state.value, "recording");

    socket.simulateServerMessage({
      type: "error",
      detail: "Audio chunk exceeds maximum allowed size",
    });

    assert.equal(client.state.value, "error");
    assert.equal(client.error.value, "Audio chunk exceeds maximum allowed size");
    assert.equal(env.stoppedTracks.length, 1);

    // Retrying sends config so backend resets stale session state before next-round chunks
    await client.connect("Maine Coon");
    assert.equal(client.error.value, null);
    assert.deepEqual(socket.sent, [
      JSON.stringify({ type: "config", breed_preference: "Maine Coon" }),
      JSON.stringify({ type: "config", breed_preference: "Maine Coon" }),
    ]);

    client.disconnect();
  } finally {
    env.restore();
  }
});
