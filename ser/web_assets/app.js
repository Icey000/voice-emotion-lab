"use strict";
const el = id => document.getElementById(id);
let recorder, stream, recordingTimer, audioURL, lastData = null, lastPurpose = null;
let lang = (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";

const I18N = {
  en: {
    course: "Social Robotics · Speech Emotion Recognition",
    title: "Voice Emotion Lab",
    langBtn: "中文 / EN",
    listenHead: "Listen to a voice",
    listenDesc: "Record a short phrase or choose an audio file. The models use up to three seconds from the middle. Audio is processed in memory.",
    startRec: "Start recording",
    stopRec: "Stop recording",
    upload: "Choose audio file",
    ready: "Ready",
    melHead: "Mel spectrogram",
    captionInit: "Record or choose audio to see its spectrum.",
    captionWait: "Waiting for audio.",
    captionSpec: "64 Mel bands · 0–8 kHz, low to high · brighter bins have greater power (−85 to −20 dB).",
    predHead: "Model predictions",
    processing: "Processing audio…",
    tooBig: "Choose an audio file under 24 MB.",
    tooLong: "Choose a clip of 30 seconds or less.",
    predFailed: "Prediction failed.",
    predReady: "Prediction ready.",
    badRec: "Unable to read this recording.",
    recording: "Recording… stops after 10 seconds.",
    micFail: "Microphone unavailable. Choose a file or allow microphone access.",
    modelPreview: "Local preview weights · trained on a small sample for integration testing.",
    modelReady: "Five-class voice emotion prediction · Scratch CNN vs Transfer CNN.",
    modelUnavail: "Models unavailable.",
    titles: {scratch: "Scratch CNN", scratch_wide: "Wide Scratch CNN", resnet18: "ResNet18", cnn14: "PANNs Cnn14"},
    emotions: {Happy: "Happy", Neutral: "Neutral", Sad: "Sad", Disgust: "Disgust", Anger: "Anger"}
  },
  zh: {
    course: "社交机器人 · 语音情绪识别实验台",
    title: "Voice Emotion Lab 语音情绪识别",
    langBtn: "EN / 中文",
    listenHead: "语音输入",
    listenDesc: "点击录制一段话，或上传本地音频文件。模型会截取中间最多 3 秒语音并在内存中完成推理。",
    startRec: "开始录音",
    stopRec: "停止录音",
    upload: "选择音频文件",
    ready: "就绪",
    melHead: "Mel 声谱图",
    captionInit: "录音或上传音频后，此处将显示对应的声谱图。",
    captionWait: "等待音频输入…",
    captionSpec: "64 维 Mel 频带 · 0–8 kHz 从下到上升高 · 越亮表示能量越高（−85 至 −20 dB）。",
    predHead: "双模型情绪预测",
    processing: "正在处理音频…",
    tooBig: "请选择小于 24 MB 的音频文件。",
    tooLong: "请选择不超过 30 秒的音频片段。",
    predFailed: "预测失败。",
    predReady: "预测完成。",
    badRec: "无法解析当前录音文件。",
    recording: "正在录音… 10 秒后自动停止。",
    micFail: "无法访问麦克风，请允许麦克风权限或选择本地音频文件。",
    modelPreview: "本地预览联调权重 · 小样本训练，仅用于接口验证。",
    modelReady: "五类语音情绪识别 · 从零训练 CNN 与迁移学习 CNN 并排对比。",
    modelUnavail: "模型服务暂不可用。",
    titles: {scratch: "从零训练 CNN", scratch_wide: "加宽版从零 CNN", resnet18: "ResNet18 迁移", cnn14: "PANNs Cnn14 迁移"},
    emotions: {Happy: "Happy 开心", Neutral: "Neutral 平静", Sad: "Sad 悲伤", Disgust: "Disgust 厌恶", Anger: "Anger 愤怒"}
  }
};

const t = () => I18N[lang];
const message = text => { el("status").textContent = text; };

function applyLanguage() {
  const d = t();
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  el("course-tag").textContent = d.course;
  el("page-title").textContent = d.title;
  el("lang-toggle").textContent = d.langBtn;
  el("listen-head").textContent = d.listenHead;
  el("listen-desc").textContent = d.listenDesc;
  el("upload-label").textContent = d.upload;
  el("mel-head").textContent = d.melHead;
  el("pred-head").textContent = d.predHead;
  const isRec = recorder && recorder.state === "recording";
  el("record").textContent = isRec ? d.stopRec : d.startRec;
  if (lastPurpose !== null) {
    el("model-status").textContent = lastPurpose ? d.modelPreview : d.modelReady;
  }
  if (lastData) {
    showResult(lastData);
    message(d.predReady);
  } else {
    el("caption").textContent = d.captionInit;
    message(d.ready);
  }
}

function showResult(data) {
  lastData = data;
  const d = t();
  const mel = data.mel_db, rows = mel.length, cols = mel[0].length;
  const canvas = el("mel"), ctx = canvas.getContext("2d");
  canvas.width = cols; canvas.height = rows;
  const image = ctx.createImageData(cols, rows);
  for (let m = 0; m < rows; m++) {
    for (let tIdx = 0; tIdx < cols; tIdx++) {
      const v = Math.max(0, Math.min(1, (mel[m][tIdx] + 85) / 65));
      const i = 4 * ((rows - m - 1) * cols + tIdx);
      image.data.set([15 + 235*v*v, 32+175*v, 45+76*Math.sin(Math.PI*v), 255], i);
    }
  }
  ctx.putImageData(image, 0, 0);
  el("caption").textContent = d.captionSpec;
  el("time").textContent = ((cols-1)*data.hop_seconds + data.window_seconds).toFixed(2) + " s";
  el("results").replaceChildren();
  for (const [name, result] of Object.entries(data.predictions)) {
    const box = document.createElement("article"), head = document.createElement("h3");
    head.textContent = (d.titles[name] || name) + " · " + (d.emotions[result.label] || result.label);
    box.append(head);
    for (const label of data.labels) {
      const line = document.createElement("div"), key = document.createElement("span");
      const bar = document.createElement("progress"), value = document.createElement("output");
      line.className = "line"; key.textContent = d.emotions[label] || label;
      bar.max = 1; bar.value = result.probabilities[label]; bar.setAttribute("aria-label", label);
      value.textContent = (bar.value*100).toFixed(1) + "%";
      line.append(key,bar,value); box.append(line);
    }
    el("results").append(box);
  }
}

function resetResult() {
  lastData = null;
  el("results").replaceChildren(); el("time").textContent = "";
  const c = el("mel"); c.getContext("2d").clearRect(0,0,c.width,c.height);
  el("caption").textContent = t().captionWait;
}

async function submitAudio(blob) {
  resetResult();
  el("record").disabled = true; el("upload").disabled = true;
  let context;
  const d = t();
  try {
    message(d.processing);
    if (blob.size > 24 * 1024 * 1024) throw Error(d.tooBig);
    if (audioURL) URL.revokeObjectURL(audioURL);
    audioURL = URL.createObjectURL(blob); el("audio").src = audioURL; el("audio").hidden = false;
    context = new AudioContext({sampleRate:16000});
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    if (decoded.duration > 30) throw Error(d.tooLong);
    const pcm = new Float32Array(decoded.length);
    for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
      const v = decoded.getChannelData(ch);
      for (let i=0; i<v.length; i++) pcm[i] += v[i] / decoded.numberOfChannels;
    }
    for (let i=0; i<pcm.length; i++) pcm[i] = Math.max(-1, Math.min(1, pcm[i]));
    const rsp = await fetch("/api/predict?rate="+decoded.sampleRate, {method:"POST",
      headers:{"Content-Type":"application/octet-stream"}, body:pcm});
    const data = await rsp.json();
    if (!rsp.ok) throw Error(data.error || d.predFailed);
    showResult(data); message(t().predReady);
  } catch(e) { message(e.message || t().badRec); }
  finally { if (context) await context.close(); el("record").disabled=false; el("upload").disabled=false; }
}

el("lang-toggle").onclick = () => {
  lang = lang === "zh" ? "en" : "zh";
  applyLanguage();
};

el("upload").onchange = e => { const f=e.target.files[0]; if(f) submitAudio(f); e.target.value=""; };
el("record").onclick = async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  el("record").disabled = true; el("upload").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:true});
    const chunks = []; recorder = new MediaRecorder(stream);
    recorder.ondataavailable = e => { if(e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      clearTimeout(recordingTimer); stream.getTracks().forEach(tTrack=>tTrack.stop());
      el("record").setAttribute("aria-pressed","false"); el("record").textContent = t().startRec;
      submitAudio(new Blob(chunks,{type:recorder.mimeType}));
    };
    recorder.start(); el("record").disabled=false; el("record").setAttribute("aria-pressed","true");
    el("record").textContent = t().stopRec; resetResult(); message(t().recording);
    recordingTimer = setTimeout(()=>{if(recorder.state==="recording") recorder.stop();},10000);
  } catch(e) { if(stream) stream.getTracks().forEach(tTrack=>tTrack.stop());
    el("record").disabled=false; el("upload").disabled=false; message(t().micFail); }
};

applyLanguage();
fetch("/api/status").then(r=>r.json()).then(data=>{
  lastPurpose = Object.values(data.models).includes("local_cpu_preview");
  el("model-status").textContent = lastPurpose ? t().modelPreview : t().modelReady;
}).catch(()=>message(t().modelUnavail));
