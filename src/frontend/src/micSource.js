import { useEffect, useState } from "react";

/** Which microphone is used: "device" (the browser's own mic, always listening - the default) or "pi" (the Raspberry Pi's
 *  external mic, push-to-talk through pi_mic_agent.py). */
const KEY = "hva.micSource";
const EVENT = "hva-mic-source";

export function getMicSource() {
  try { return localStorage.getItem(KEY) === "pi" ? "pi" : "device"; } catch { return "device"; }     // older values (auto/laptop) mean the device mic
}

export function setMicSource(v) {
  try { localStorage.setItem(KEY, v); } catch {}
  window.dispatchEvent(new CustomEvent(EVENT, { detail: v }));
}

export function useMicSource() {
  const [src, setSrc] = useState(getMicSource);
  useEffect(() => {
    const on = (e) => setSrc(e.detail);
    window.addEventListener(EVENT, on);
    return () => window.removeEventListener(EVENT, on);
  }, []);
  return src;
}
