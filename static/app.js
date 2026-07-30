const $ = (selector) => document.querySelector(selector)
const $$ = (selector) => [...document.querySelectorAll(selector)]

const script = $('#script')
const references = $('#references')
const history = $('#history')
const message = $('#message')
const generateButton = $('#generate')
const historyItems = []
const knownMlxModels = new Set()
let latestHealthStatus = null
let generationInProgress = false
let generationTimerId = null
let generationStartedAt = 0
let activeGenerationPlan = null

function setMessage(text, isError = false) {
  message.textContent = text
  message.classList.toggle('error', isError)
}

function insertText(value) {
  const start = script.selectionStart
  const end = script.selectionEnd
  script.setRangeText(value, start, end, 'end')
  script.focus()
}

function renumberReferences() {
  $$('.reference-card').forEach((card, index) => {
    card.querySelector('.speaker-number').textContent = index
  })
}

function addReference() {
  const fragment = $('#reference-template').content.cloneNode(true)
  const card = fragment.querySelector('.reference-card')
  card.querySelector('.remove-reference').addEventListener('click', () => {
    card.remove()
    renumberReferences()
  })
  references.append(fragment)
  renumberReferences()
}

function wireRange(inputId, outputId, formatter = (value) => value) {
  const input = $(`#${inputId}`)
  const output = $(`#${outputId}`)
  const update = () => { output.value = formatter(input.value) }
  input.addEventListener('input', update)
  update()
}

function selectedFishModelIsReady() {
  if (!latestHealthStatus) return false
  if (latestHealthStatus.platform === 'cuda') {
    return (latestHealthStatus.cuda_models || []).some((model) => model.id === $('#fish-model').value)
  }
  return $('#fish-model').value.startsWith('mlx_')
    ? latestHealthStatus.mlx_speech_ready
    : latestHealthStatus.fish_ready
}

function updateGenerateButton() {
  generateButton.disabled = generationInProgress || !selectedFishModelIsReady()
}

function formatSeconds(seconds) {
  const rounded = Math.max(0, Math.round(seconds))
  const minutes = Math.floor(rounded / 60)
  const remainder = rounded % 60
  return minutes ? `${minutes}m ${String(remainder).padStart(2, '0')}s` : `${remainder}s`
}

function generationPlan() {
  const text = script.value.trim()
  const words = text ? text.split(/\s+/).length : 0
  const audioSeconds = words / 2.5
  const modelId = $('#fish-model').value
  const summary = latestHealthStatus?.benchmark_summary || {}
  const model = summary.models?.[modelId]
  if (!words || !model?.rtf) return null
  const warmSeconds = Math.max(1, audioSeconds * Number(model.rtf))
  const switchesModel = latestHealthStatus?.platform === 'cuda' && latestHealthStatus?.cuda_active_model !== modelId
  const coldSeconds = switchesModel ? Number(model.cold_switch_seconds || 0) : 0
  return { audioSeconds, warmSeconds, coldSeconds, totalSeconds: warmSeconds + coldSeconds, source: summary.source, rtf: model.rtf }
}

function updatePerformanceContext() {
  const context = $('#performance-context')
  const source = $('#performance-source')
  const plan = generationPlan()
  if (!plan) {
    source.textContent = latestHealthStatus?.benchmark_summary?.source || 'Awaiting benchmark'
    context.textContent = 'No matching benchmark is available for this selected model and text yet.'
    return
  }
  source.textContent = plan.source
  const coldNote = plan.coldSeconds
    ? ` Switching/loading this model can add about ${formatSeconds(plan.coldSeconds)}.`
    : ' The selected model is already warm.'
  context.textContent = `About ${formatSeconds(plan.audioSeconds)} of speech; estimated warm generation ${formatSeconds(plan.warmSeconds)} (RTF ${plan.rtf}).${coldNote}`
}

function updateLongFormWarning() {
  const warning = $('#long-form-warning')
  const words = script.value.trim().split(/\s+/).filter(Boolean).length
  const estimatedAudioSeconds = words / 2.5
  const maxTokens = Number($('#max-tokens').value) || 1024
  // Local S2 runs in this lab commonly consume around 20 semantic tokens per
  // second. Warn before the cap rather than claiming the estimate is exact.
  const safeSeconds = (maxTokens / 20) * 0.8
  const needsLongForm = estimatedAudioSeconds > safeSeconds
  const longFormEnabled = $('#long-form').checked
  warning.classList.toggle('hidden', !needsLongForm)
  warning.classList.toggle('ready', needsLongForm && longFormEnabled)
  if (!needsLongForm) return
  if (longFormEnabled) {
    warning.textContent = `Long-form WAV is enabled. This ~${formatSeconds(estimatedAudioSeconds)} script will be split into safe chunks and joined into one audio file.`
  } else {
    warning.textContent = `This script is estimated at ~${formatSeconds(estimatedAudioSeconds)} of speech, which may exceed the current ${maxTokens}-token single-request limit and truncate. Expand Long-form audio and enable Long-form WAV before generating.`
  }
}

function renderGenerationTimer() {
  const timer = $('#generation-timer')
  if (!generationInProgress || !generationStartedAt) {
    timer.textContent = 'Not generating'
    return
  }
  const elapsed = (Date.now() - generationStartedAt) / 1000
  const expected = activeGenerationPlan?.totalSeconds
  if (!expected) {
    timer.textContent = `Generating · elapsed ${formatSeconds(elapsed)}`
    return
  }
  const remaining = expected - elapsed
  timer.textContent = remaining >= 0
    ? `Generating · elapsed ${formatSeconds(elapsed)} · estimated remaining ${formatSeconds(remaining)}`
    : `Generating · elapsed ${formatSeconds(elapsed)} · beyond the benchmark estimate (generation is still active)`
}

function startGenerationTimer() {
  activeGenerationPlan = generationPlan()
  generationStartedAt = Date.now()
  renderGenerationTimer()
  generationTimerId = window.setInterval(renderGenerationTimer, 250)
}

function stopGenerationTimer() {
  if (generationTimerId) window.clearInterval(generationTimerId)
  generationTimerId = null
  generationStartedAt = 0
  activeGenerationPlan = null
  renderGenerationTimer()
}

function updateLongFormEstimate() {
  const estimate = $('#long-form-estimate')
  const enabled = $('#long-form').checked
  const selectedModel = $('#fish-model').value
  if (!enabled) {
    estimate.textContent = 'Enable long-form mode to see a local hardware estimate.'
    return
  }
  const words = script.value.trim().split(/\s+/).filter(Boolean).length
  const audioSeconds = words / 2.5
  const chunkChars = Number($('#long-form-chars').value) || 900
  const chunks = Math.max(1, Math.ceil(script.value.length / chunkChars))
  const summary = latestHealthStatus?.benchmark_summary || {}
  const modelEstimate = summary.models?.[selectedModel]
  if (!modelEstimate?.rtf) {
    estimate.textContent = `About ${Math.round(audioSeconds)}s of speech across ~${chunks} chunk${chunks === 1 ? '' : 's'}. Run this install's benchmark for a hardware-specific time estimate.`
    return
  }
  const generationSeconds = audioSeconds * Number(modelEstimate.rtf)
  estimate.textContent = `Estimated ${Math.ceil(generationSeconds)}s generation for ~${Math.round(audioSeconds)}s of speech in ~${chunks} chunk${chunks === 1 ? '' : 's'} (${summary.source}, warm-model RTF ${modelEstimate.rtf}). First use after a switch can take longer.`
}

function updateBenchmarkStatus() {
  const status = latestHealthStatus?.benchmark_job || {}
  const element = $('#benchmark-status')
  const button = $('#run-benchmark')
  const progress = $('#benchmark-progress')
  const panel = $('#benchmark-panel')
  const badge = $('#benchmark-badge')
  const hasSavedBenchmark = latestHealthStatus?.benchmark_summary?.source === 'this install'
  panel.classList.toggle('benchmark-complete', hasSavedBenchmark && status.state !== 'running')
  badge.classList.toggle('hidden', !hasSavedBenchmark || status.state === 'running')
  if (status.state === 'running') {
    const models = status.models || []
    const completed = Number(status.completed_models || 0)
    const active = status.active_model || 'the first selected model'
    const elapsed = status.started_at ? Math.max(0, Math.floor(Date.now() / 1000 - Number(status.started_at))) : 0
    const position = models.length ? ` Model ${Math.min(completed + 1, models.length)} of ${models.length}.` : ''
    element.textContent = `Benchmark running for ${elapsed}s: ${active} is loading or completing its three warm runs.${position} The GPU is intentionally occupied until this model finishes.`
    progress.classList.remove('hidden')
    progress.max = Math.max(models.length, 1)
    progress.value = Math.min(completed, progress.max)
    button.disabled = true
  } else if (status.state === 'complete') {
    element.textContent = 'Benchmark complete. This install’s results are now being used for long-form estimates and remain in benchmarks/results.'
    progress.classList.add('hidden')
    button.disabled = false
  } else if (status.state === 'failed') {
    element.textContent = status.error || 'Benchmark failed; inspect the local benchmark log and try again.'
    progress.classList.add('hidden')
    button.disabled = false
  } else {
    element.textContent = latestHealthStatus?.benchmark_summary?.source === 'this install'
      ? 'A benchmark for this install is saved and is now used for long-form estimates. Run again only when the model, driver, or optimization profile changes.'
      : 'Uses every compatible installed model, one cold switch, and three warm short WAV runs. Results stay local.'
    progress.classList.add('hidden')
    button.disabled = false
  }
}

function setFishModelMode() {
  const selectedModel = $('#fish-model').value || 'pytorch'
  const isMlx = selectedModel.startsWith('mlx_')
  const isCuda = selectedModel.startsWith('cuda_')
  $('#fish-model-help').textContent = selectedModel === 'mlx_4bit'
    ? 'Uses the 4-bit MLX text model and the verified S2 codec. Upload one reference clip; it returns WAV, maximum tokens, and a repeatable seed.'
    : isMlx
      ? 'Uses an MLX-native S2 build with its matching codec. Upload one reference clip; it returns WAV, maximum tokens, and a repeatable seed.'
      : isCuda
        ? 'CUDA model switching is lazy: this model loads for the first request, remains warm for later requests, and replaces the prior CUDA model only if you select another one.'
      : 'Full model supports saved references, multiple clips, and streaming WAV.'
  $('#reference-id').disabled = isMlx
  $('#memory-cache').disabled = isMlx
  $('#temperature').disabled = isMlx
  $('#top-p').disabled = isMlx
  $('#repetition').disabled = isMlx
  $('#chunk-length').disabled = isMlx
  $('#seed').disabled = false
  $('#normalize').disabled = isMlx
  $('#long-form').disabled = isMlx
  $('#long-form-chars').disabled = isMlx || !$('#long-form').checked
  if (isMlx) {
    $('#streaming').checked = false
    $('#streaming').disabled = true
    $('#long-form').checked = false
    $('#format').value = 'wav'
    $('#format').disabled = true
  } else {
    $('#streaming').disabled = false
    $('#format').disabled = false
  }
  updateLongFormEstimate()
  updatePerformanceContext()
  updateLongFormWarning()
}

function setFishModelOptions(status) {
  const fishModelSelect = $('#fish-model')
  const previousValue = fishModelSelect.value
  const mlxModels = status.mlx_speech_models || {}
  if (status.mlx_speech_ready) {
    if (mlxModels.mlx_8bit) knownMlxModels.add('mlx_8bit')
    if (mlxModels.mlx_4bit) knownMlxModels.add('mlx_4bit')
  }

  const options = []
  if (status.platform === 'cuda') {
    ;(status.cuda_models || []).forEach((model) => {
      options.push({ value: model.id, label: model.label })
    })
  } else {
    if (status.lab_mode !== 'mlx' && status.pytorch_installed) {
      options.push({ value: 'pytorch', label: 'S2 Pro base model (BF16, PyTorch / MPS)' })
    }
    if (knownMlxModels.has('mlx_8bit')) {
      options.push({ value: 'mlx_8bit', label: 'S2 Pro MLX 8-bit (matching MLX codec)' })
    }
    if (knownMlxModels.has('mlx_4bit')) {
      options.push({ value: 'mlx_4bit', label: 'S2 Pro MLX 4-bit (shared matching codec)' })
    }
  }

  fishModelSelect.replaceChildren(...options.map(({ value, label }) => {
    const option = document.createElement('option')
    option.value = value
    option.textContent = label
    return option
  }))
  fishModelSelect.value = options.some((option) => option.value === previousValue)
    ? previousValue
    : options[0]?.value || 'pytorch'
  fishModelSelect.disabled = options.length === 0
  if (options.length === 0) {
    setMessage('No compatible local Fish model is ready yet.', true)
  }
  setFishModelMode()
  updateGenerateButton()
  updateLongFormEstimate()
  updatePerformanceContext()
  updateLongFormWarning()
}

async function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result).split(',', 2)[1])
    reader.onerror = () => reject(new Error(`Could not read ${file.name}`))
    reader.readAsDataURL(file)
  })
}

async function buildFishRequest() {
  const referenceId = $('#reference-id').value.trim()
  const sourceCards = $$('.reference-card')
  const sourceReferences = []
  for (const card of sourceCards) {
    const file = card.querySelector('.reference-audio').files[0]
    const text = card.querySelector('.reference-text').value.trim()
    if (!file && !text) continue
    if (!file || !text) throw new Error('Every reference clip needs both audio and its exact transcript.')
    sourceReferences.push({ audio: await fileToBase64(file), text })
  }
  if (referenceId && sourceReferences.length) {
    throw new Error('Use a saved reference ID or uploaded clips, not both in the same request.')
  }

  let format = $('#format').value
  const longForm = $('#long-form').checked
  const streaming = longForm ? false : $('#streaming').checked
  if (longForm) {
    format = 'wav'
    $('#format').value = 'wav'
  }
  if (streaming && format !== 'wav') {
    format = 'wav'
    $('#format').value = 'wav'
  }
  const seedText = $('#seed').value.trim()
  const payload = {
    fish_model: $('#fish-model').value,
    text: script.value,
    chunk_length: Number($('#chunk-length').value),
    max_new_tokens: Number($('#max-tokens').value),
    top_p: Number($('#top-p').value),
    repetition_penalty: Number($('#repetition').value),
    temperature: Number($('#temperature').value),
    format,
    normalize: $('#normalize').checked,
    use_memory_cache: $('#memory-cache').checked ? 'on' : 'off',
    streaming,
    long_form: longForm,
    long_form_chunk_chars: Number($('#long-form-chars').value),
  }
  if (referenceId) payload.reference_id = referenceId
  if (sourceReferences.length) payload.references = sourceReferences
  if (seedText) payload.seed = Number(seedText)
  return payload
}

function filenameFor(contentType) {
  const extensions = { 'audio/mpeg': 'mp3', 'audio/wav': 'wav', 'audio/ogg': 'opus', 'audio/pcm': 'pcm' }
  return `tts-lab-${Date.now()}.${extensions[contentType] || 'audio'}`
}

function summarizeRequest(request) {
  const summary = { ...request }
  if (summary.references) {
    summary.references = summary.references.map((reference, index) => ({
      speaker: index,
      transcript: reference.text,
      audio: 'attached locally',
    }))
  }
  return summary
}

function renderHistory() {
  history.replaceChildren()
  if (!historyItems.length) {
    const empty = document.createElement('p')
    empty.className = 'history-empty'
    empty.textContent = 'Generated audio will appear here for comparison during this session.'
    history.append(empty)
    return
  }
  historyItems.forEach((item) => {
    const card = document.createElement('article')
    card.className = 'generation card'
    const title = document.createElement('h3')
    title.textContent = item.title
    const info = document.createElement('p')
    info.textContent = `${item.elapsed} · ${item.size} KB · ${item.timestamp}`
    const audio = document.createElement('audio')
    audio.controls = true
    audio.src = item.url
    const download = document.createElement('a')
    download.className = 'download'
    download.href = item.url
    download.download = item.filename
    download.textContent = 'Download audio'
    const details = document.createElement('details')
    const summary = document.createElement('summary')
    summary.textContent = 'Request settings'
    const pre = document.createElement('pre')
    pre.textContent = JSON.stringify(item.request, null, 2)
    details.append(summary, pre)
    card.append(title, info, audio, download, details)
    history.append(card)
  })
}

async function generateAudio() {
  const text = script.value.trim()
  if (!text) {
    setMessage('Enter a script before generating.', true)
    return
  }
  generationInProgress = true
  updateGenerateButton()
  startGenerationTimer()
  const selectedCuda = $('#fish-model').value.startsWith('cuda_')
  setMessage(selectedCuda && $('#fish-model').value !== latestHealthStatus?.cuda_active_model
    ? 'Loading and switching to the selected CUDA model…'
    : 'Generating audio…')
  try {
    const fishModelLabel = $('#fish-model').options[$('#fish-model').selectedIndex].text
    const request = await buildFishRequest()
    const endpoint = '/api/fish/tts'
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    })
    if (!response.ok) {
      const error = await response.json().catch(() => ({ error: `Request failed (${response.status})` }))
      throw new Error(error.error || `Request failed (${response.status})`)
    }
    const blob = await response.blob()
    const elapsed = response.headers.get('X-Generation-Seconds') || '—'
    const switchSeconds = response.headers.get('X-Model-Switch-Seconds')
    const longFormChunks = response.headers.get('X-Long-Form-Chunks')
    const contentType = response.headers.get('Content-Type') || 'audio/wav'
    const url = URL.createObjectURL(blob)
    historyItems.unshift({
      title: fishModelLabel,
      elapsed: `${elapsed}s${longFormChunks ? ` · ${longFormChunks} joined chunks` : ''}${switchSeconds && Number(switchSeconds) > 0 ? ` · ${switchSeconds}s load/switch` : ''}`,
      size: Math.max(1, Math.round(blob.size / 1024)),
      timestamp: new Date().toLocaleTimeString(),
      url,
      filename: filenameFor(contentType),
      request: summarizeRequest(request),
    })
    renderHistory()
    setMessage(longFormChunks
      ? `Long-form WAV generated in ${elapsed}s from ${longFormChunks} joined chunks.`
      : switchSeconds && Number(switchSeconds) > 0
      ? `Generated in ${elapsed}s including ${switchSeconds}s to load/switch the model.`
      : `Generated in ${elapsed}s. Compare it with another run or download it.`)
  } catch (error) {
    setMessage(error.message || 'Could not generate audio.', true)
  } finally {
    generationInProgress = false
    stopGenerationTimer()
    updateGenerateButton()
  }
}

async function refreshHealth() {
  const health = $('#health')
  try {
    const response = await fetch('/api/health', { cache: 'no-store' })
    const status = await response.json()
    latestHealthStatus = status
    const mlxModels = status.mlx_speech_models || {}
    setFishModelOptions(status)
    updateGenerateButton()
    updateLongFormEstimate()
    updatePerformanceContext()
    updateBenchmarkStatus()
    health.textContent = status.platform === 'cuda'
      ? `${status.message} · ${(status.cuda_models || []).length} CUDA model${(status.cuda_models || []).length === 1 ? '' : 's'} installed${status.cuda_active_model ? ` · ${status.fish_model_name} active` : ''}`
      : status.mlx_speech_ready
      ? `${status.message} · MLX 8-bit${mlxModels.mlx_4bit ? ' + 4-bit' : ''} available`
      : status.message
    const locallyUsable = status.platform === 'cuda'
      ? (status.cuda_models || []).length > 0
      : status.fish_ready
    health.className = `status ${locallyUsable ? 'status-ready' : 'status-waiting'}`
  } catch {
    health.textContent = 'Lab server unavailable'
    health.className = 'status status-error'
  }
}

$$('[data-insert]').forEach((button) => button.addEventListener('click', () => insertText(button.dataset.insert)))
$('#add-custom-tag').addEventListener('click', () => {
  const customTag = $('#custom-tag')
  const direction = customTag.value.trim()
  if (direction) {
    insertText(`[${direction}] `)
    customTag.value = ''
  }
})
$('#add-reference').addEventListener('click', addReference)
$('#clear-history').addEventListener('click', () => {
  historyItems.forEach((item) => URL.revokeObjectURL(item.url))
  historyItems.splice(0)
  renderHistory()
})
$('#streaming').addEventListener('change', (event) => {
  if (event.target.checked) {
    $('#format').value = 'wav'
    setMessage('Streaming uses WAV output.')
  }
})
$('#long-form').addEventListener('change', () => {
  if ($('#long-form').checked) {
    $('#streaming').checked = false
    $('#format').value = 'wav'
    setMessage('Long-form mode keeps the model warm, joins complete WAV chunks, and cannot stream.')
  }
  setFishModelMode()
  updateLongFormEstimate()
  updateLongFormWarning()
})
$('#long-form-chars').addEventListener('input', updateLongFormEstimate)
script.addEventListener('input', () => {
  updateLongFormEstimate()
  updatePerformanceContext()
  updateLongFormWarning()
})
$('#max-tokens').addEventListener('input', updateLongFormWarning)
$('#run-benchmark').addEventListener('click', async () => {
  try {
    const response = await fetch('/api/benchmarks/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ warm_runs: 3 }),
    })
    if (!response.ok) throw new Error('Could not start the local benchmark.')
    const status = await response.json()
    latestHealthStatus = { ...(latestHealthStatus || {}), benchmark_summary: status.summary, benchmark_job: status.job }
    updateBenchmarkStatus()
    setMessage('Local benchmark started. The model will stay warm for each model’s repeated samples.')
  } catch (error) {
    setMessage(error.message || 'Could not start the local benchmark.', true)
  }
})
$('#fish-model').addEventListener('change', () => {
  setFishModelMode()
  updateGenerateButton()
})
generateButton.addEventListener('click', generateAudio)
wireRange('temperature', 'temperature-value', (value) => Number(value).toFixed(2))
wireRange('top-p', 'top-p-value', (value) => Number(value).toFixed(2))
wireRange('repetition', 'repetition-value', (value) => Number(value).toFixed(2))
wireRange('chunk-length', 'chunk-length-value')
addReference()
setFishModelMode()
renderHistory()
refreshHealth()
setInterval(refreshHealth, 5000)
