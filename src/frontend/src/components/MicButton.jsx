import React, { useState } from "react";
import { api, stopSpeaking } from "../api.js";
import { useMicSource } from "../micSource.js";
import { useVoice, voice } from "../voice.js";

const LABEL = {
  starting: "Starting the microphone…", listening: "Listening - just speak", hearing: "Hearing you…", transcribing: "Transcribing…",
  paused: "Paused while I answer", muted: "Microphone muted - tap to listen again", "needs-tap": "Tap anywhere to start listening",
  blocked: "Microphone unavailable", off: "Microphone off",
};

/** Browser mic: the always-on listener (voice.js) runs by itself, so this button only shows its state and mutes/unmutes it.
 *  Raspberry Pi mic: push-to-talk through the backend relay (click to start, click again to stop). */
export default function MicButton({ onText, disabled }) {
  const source = useMicSource();
  const v = useVoice();
  const [remoteId, setRemoteId] = useState(null);     // non-null while the Pi is recording
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  if (source !== "pi") {
    const live = v.status === "listening" || v.status === "hearing";
    return (
      <span className="mic-wrap">
        <button type="button" className={`mic ${v.status === "hearing" ? "rec" : live ? "listen" : ""}`}
                onClick={() => (v.status === "blocked" || v.status === "off" ? voice.start() : voice.setMuted(!v.muted))}
                title={v.error || LABEL[v.status] || ""} aria-label={LABEL[v.status] || "Microphone"}>
          {v.muted || v.status === "blocked" || v.status === "off" ? "🔇" : "🎤"}
        </button>
      </span>
    );
  }

  const toggle = async () => {
    setErr("");
    if (remoteId) {                                   // stop the Pi recording
      const id = remoteId;
      setRemoteId(null);
      setBusy(true);
      try {
        const { text } = await api.remoteStop(id);
        text ? onText(text) : setErr("No speech detected.");
      } catch (e) {
        setErr("Transcription failed: " + e.message);
      } finally {
        setBusy(false);
      }
      return;
    }
    stopSpeaking();                                   // the bot's own voice must not leak into a Pi mic next to the speaker
    setBusy(true);
    try {
      setRemoteId((await api.remoteStart()).id);
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <span className="mic-wrap">
      <button type="button" className={`mic ${remoteId ? "rec" : ""}`} onClick={toggle} disabled={disabled || busy}
              title={remoteId ? "Recording on the Raspberry Pi - click to stop" : "Speak into the Raspberry Pi mic"}>
        {busy ? "…" : remoteId ? "■" : "🎤"}
      </button>
      {remoteId && <span className="small">recording on Raspberry Pi…</span>}
      {err && <span className="err small">{err}</span>}
    </span>
  );
}
