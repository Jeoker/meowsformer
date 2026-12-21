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
}

function installBrowserGlobals() {
  const prevWindow = globalThis.window;
  const prevWebSocket = globalThis.WebSocket;
  FakeWebSocket.instances = [];

  globalThis.window = {
    location: { protocol: "http:", host: "localhost:5173" },
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };
  globalThis.WebSocket = FakeWebSocket;

  return () => {
    globalThis.window = prevWindow;
    globalThis.WebSocket = prevWebSocket;
    FakeWebSocket.instances = [];
  };
}

test("reset() during CONNECTING rejects pending connect and allows immediate reconnect", async () => {
  const restore = installBrowserGlobals();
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
    restore();
  }
});

test("disconnect() during CONNECTING followed synchronously by reconnect does not clobber new pendingConnect", async () => {
  const restore = installBrowserGlobals();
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
    restore();
  }
});
