"use strict";
const el = id => document.getElementById(id);
let recorder, stream, recordingTimer, audioURL;
const titles = {scratch: "Scratch CNN", scratch_wide: "Wide Scratch CNN", resnet18: "ResNet18", cnn14: "PANNs Cnn14"};
const message = text => { el("status").textContent = text; };

function showResult(data) {
  const mel = data.mel_db, rows = mel.length, cols = mel[0].length;
  const canvas = el("mel"), ctx = canvas.getContext("2d");
  canvas.width = cols; canvas.height = rows;
  const image = ctx.createImageData(cols, rows);
  for (let m = 0; m < rows; m++) {
    for (let t = 0; t < cols; t++) {
      const v = Math.max(0, Math.min(1, (mel[m][t] + 85) / 65));
      const i = 4 * ((rows - m - 1) * cols + t);
      image.data.set([15 + 235*v*v, 32+175*v, 45+76*Math.sin(Math.PI*v), 255], i);
    }
  }
  ctx.putImageData(image, 0, 0);
  el("caption").textContent = "64 Mel bands · 0–8 kHz, low to high · brighter bins have greater power (−85 to −20 dB).";
  el("time").textContent = ((cols-1)*data.hop_seconds + data.window_seconds).toFixed(2) + " s";
  el("results").replaceChildren();
  for (const [name, result] of Object.entries(data.predictions)) {
    const box = document.createElement("article"), head = document.createElement("h3");
    head.textContent = titles[name] + " · " + result.label;
    box.append(head);
    for (const label of data.labels) {
      const line = document.createElement("div"), key = document.createElement("span");
      const bar = document.createElement("progress"), value = document.createElement("output");
      line.className = "line"; key.textContent = label;
      bar.max = 1; bar.value = result.probabilities[label]; bar.setAttribute("aria-label", label);
      value.textContent = (bar.value*100).toFixed(1) + "%";
      line.append(key,bar,value); box.append(line);
    }
    el("results").append(box);
  }
}

function resetResult() {
  el("results").replaceChildren(); el("time").textContent = "";
  const c = el("mel"); c.getContext("2d").clearRect(0,0,c.width,c.height);
  el("caption").textContent = "Waiting for audio.";
}

async function submitAudio(blob) {
  resetResult();
  el("record").disabled = true; el("upload").disabled = true;
  let context;
  try {
    message("Processing audio…");
    if (blob.size > 24 * 1024 * 1024) throw Error("Choose an audio file under 24 MB.");
    if (audioURL) URL.revokeObjectURL(audioURL);
    audioURL = URL.createObjectURL(blob); el("audio").src = audioURL; el("audio").hidden = false;
    context = new AudioContext({sampleRate:16000});
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    if (decoded.duration > 30) throw Error("Choose a clip of 30 seconds or less.");
    const pcm = new Float32Array(decoded.length);
    for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
      const v = decoded.getChannelData(ch);
      for (let i=0; i<v.length; i++) pcm[i] += v[i] / decoded.numberOfChannels;
    }
    for (let i=0; i<pcm.length; i++) pcm[i] = Math.max(-1, Math.min(1, pcm[i]));
    const rsp = await fetch("/api/predict?rate="+decoded.sampleRate, {method:"POST",
      headers:{"Content-Type":"application/octet-stream"}, body:pcm});
    const data = await rsp.json();
    if (!rsp.ok) throw Error(data.error || "Prediction failed.");
    showResult(data); message("Prediction ready.");
  } catch(e) { message(e.message || "Unable to read this recording."); }
  finally { if (context) await context.close(); el("record").disabled=false; el("upload").disabled=false; }
}

el("upload").onchange = e => { const f=e.target.files[0]; if(f) submitAudio(f); e.target.value=""; };
el("record").onclick = async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  el("record").disabled = true; el("upload").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:true});
    const chunks = []; recorder = new MediaRecorder(stream);
    recorder.ondataavailable = e => { if(e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      clearTimeout(recordingTimer); stream.getTracks().forEach(t=>t.stop());
      el("record").setAttribute("aria-pressed","false"); el("record").textContent="Start recording";
      submitAudio(new Blob(chunks,{type:recorder.mimeType}));
    };
    recorder.start(); el("record").disabled=false; el("record").setAttribute("aria-pressed","true");
    el("record").textContent="Stop recording"; resetResult(); message("Recording… stops after 10 seconds.");
    recordingTimer = setTimeout(()=>{if(recorder.state==="recording") recorder.stop();},10000);
  } catch(e) { if(stream) stream.getTracks().forEach(t=>t.stop());
    el("record").disabled=false; el("upload").disabled=false; message("Microphone unavailable. Choose a file or allow microphone access."); }
};
fetch("/api/status").then(r=>r.json()).then(data=>{
  el("model-status").textContent = Object.values(data.models).includes("local_cpu_preview")
    ? "Local preview weights · trained on a small sample for integration testing." : "Five-class voice emotion prediction.";
}).catch(()=>message("Models unavailable."));
