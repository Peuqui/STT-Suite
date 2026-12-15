import { service } from './api.js'
import { h, replaceChildren } from './dom.js'
import { t } from './i18n.js'

// The runtime configuration of the service: what a request without its own choice uses. Grouped by
// what a setting belongs to: the engine of each device, the settings of each engine, and the general ones.
export function configView({ show, fail }) {
  const root = h('div')
  let config = null
  // What this machine is called: the name of the choice "no other machine" in the list.
  let machine = ''
  let rows = []

  async function load() {
    try {
      ;[config, rows, { machine }] = await Promise.all([service.config(), service.engines(), service.status()])
      fillDraft()
      render()
    } catch (error) { fail(error) }
  }

  async function save() {
    try {
      const { changed } = await service.saveConfig(settings())
      show(changed.length === 0 ? t('nothingChanged') : t('saved', { changed: changed.join(', ') }))
      await load()
    } catch (error) { fail(error) }
  }

  // The values the form holds; only what differs from the service's is sent (and reported as changed).
  const draft = {}
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
  const settings = () => Object.fromEntries(Object.entries(draft).filter(([key, value]) => !same(value, config[key])))

  function choose(key, options, labelOf = (option) => option) {
    return h('select', { onchange: (event) => (draft[key] = event.target.value) },
      options.map((option) => h('option', { value: option, selected: option === draft[key] }, labelOf(option))))
  }

  // What a Whisper size or a Parakeet precision needs before a card takes it, in the choice itself.
  const needOf = (engine, model) => rows.find((row) => row.engine === engine && row.model === model).needed_mib
  const whisperLabel = (size) => `${size} · ${t('needsFree', { mib: needOf('whisper', size) })}`
  const parakeetLabel = (precision) => `${precision} · ${t('needsFree', { mib: needOf('parakeet', precision) })}`

  const number = (key) => h('input', { type: 'number', value: draft[key], onchange: (event) => (draft[key] = Number(event.target.value)) })
  const text = (key) => h('input', { type: 'text', value: draft[key], onchange: (event) => (draft[key] = event.target.value) })
  const check = (key, label) => h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: draft[key], onchange: (event) => (draft[key] = event.target.checked) }), label)

  // The models an engine has: Whisper sizes, or Parakeet precisions.
  const modelsOf = (engine) => (engine === 'parakeet' ? config.parakeet_qualities : config.available_models)

  function moveEntry(index, delta) {
    const target = index + delta
    if (target < 0 || target >= draft.auto_chain.length) return
    draft.auto_chain.splice(target, 0, draft.auto_chain.splice(index, 1)[0])
    render()
  }

  // A new entry of the list: the CPU engine and model the service is set to, which always takes it.
  const newEntry = () => ({ host: null, device: 'cpu', engine: config.cpu_engine, model: config.cpu_engine === 'parakeet' ? config.cpu_quality : config.cpu_model, enabled: true })

  // The names an entry may use: the machines of the form as it is now, so a renamed or removed one shows at once.
  const hostNames = () => draft.hosts.map((host) => host.name)
  const missingHosts = () => [...new Set(draft.auto_chain.map((entry) => entry.host).filter((name) => name !== null && !hostNames().includes(name)))]

  function hostSelect(entry) {
    const missing = entry.host !== null && !hostNames().includes(entry.host)
    return h('select', { onchange: (event) => { entry.host = event.target.value === '' ? null : event.target.value; render() } },
      h('option', { value: '', selected: entry.host === null }, machine),
      hostNames().map((name) => h('option', { value: name, selected: name === entry.host }, name)),
      missing ? h('option', { value: entry.host, selected: true }, `⚠ ${entry.host}`) : null)
  }

  // The machines whose suite takes a recording: a name, the address of its service and the token file, as the
  // service reads it (a path in ITS container, not in the browser's machine).
  function hostList() {
    return h('div', {},
      draft.hosts.map((host, index) => h('div', { class: 'row host' },
        h('input', { type: 'text', value: host.name, placeholder: t('hostName'), onchange: (event) => { host.name = event.target.value.trim(); render() } }),
        h('input', { type: 'text', value: host.url, placeholder: 'http://aragon:5080', onchange: (event) => (host.url = event.target.value.trim()) }),
        h('input', { type: 'text', value: host.token_file, placeholder: '/stt-token/aragon.token', onchange: (event) => (host.token_file = event.target.value.trim()) }),
        h('button', { class: 'small', onclick: () => { draft.hosts.splice(index, 1); render() } }, t('remove')))),
      h('div', { class: 'actions' }, h('button', { class: 'small', onclick: () => { draft.hosts.push({ name: '', url: '', token_file: '' }); render() } }, t('add'))),
      h('div', { class: 'fields' },
        h('label', {}, t('hostProbe')), number('host_probe_timeout_ms'),
        h('label', {}, t('hostTimeout')), number('host_timeout_s')))
  }

  // The list `device=auto` goes through from the top: each entry can be switched off, moved and changed.
  function autoList() {
    return h('div', {},
      draft.auto_chain.map((entry, index) => h('div', { class: `row chain ${entry.enabled ? '' : 'off'}` },
        h('button', { class: 'small', title: t('up'), onclick: () => moveEntry(index, -1) }, '↑'),
        h('button', { class: 'small', title: t('down'), onclick: () => moveEntry(index, 1) }, '↓'),
        h('label', { class: 'switch' }, h('input', { type: 'checkbox', checked: entry.enabled, onchange: (event) => { entry.enabled = event.target.checked; render() } }), h('span')),
        hostSelect(entry),
        h('select', { onchange: (event) => { entry.device = event.target.value; render() } },
          ['cuda', 'cpu'].map((device) => h('option', { value: device, selected: device === entry.device }, t(device === 'cuda' ? 'gpu' : 'cpu')))),
        h('select', { onchange: (event) => { entry.engine = event.target.value; entry.model = modelsOf(entry.engine)[0]; render() } },
          config.engines.map((engine) => h('option', { value: engine, selected: engine === entry.engine }, engine))),
        h('select', { onchange: (event) => { entry.model = event.target.value; render() } },
          modelsOf(entry.engine).map((model) => h('option', { value: model, selected: model === entry.model }, model))),
        h('span', { class: 'muted' }, entry.host !== null ? t('hostDecides', { host: entry.host }) : entry.device === 'cuda' ? t('needsFree', { mib: needOf(entry.engine, entry.model) }) : t('cpuAlways')),
        h('button', { class: 'small', onclick: () => { draft.auto_chain.splice(index, 1); render() } }, t('remove')))),
      h('div', { class: 'actions' }, h('button', { class: 'small', onclick: () => { draft.auto_chain.push(newEntry()); render() } }, t('add'))))
  }

  const ruleKind = (rule) => (rule.pattern === undefined || rule.pattern === null ? 'words' : 'pattern')

  function moveRule(index, delta) {
    const target = index + delta
    if (target < 0 || target >= draft.replacements.length) return
    draft.replacements.splice(target, 0, draft.replacements.splice(index, 1)[0])
    render()
  }

  // Changing the kind of a rule keeps what was typed: the variants become the pattern (joined with |) and back.
  function changeRuleKind(rule, kind) {
    if (kind === 'words') { rule.variants = rule.pattern ? [rule.pattern] : []; delete rule.pattern } else { rule.pattern = rule.variants.join('|'); delete rule.variants }
    render()
  }

  // What was last tried with the probe, kept while the form is drawn again.
  const probe = { text: '', result: null }

  async function tryReplacements() {
    try {
      probe.result = (await service.tryReplacements(probe.text, draft.replacements)).text
      render()
    } catch (error) { fail(error) }
  }

  // The replacement list: what the recognition gets wrong, rule by rule from the top; each rule is words (whole
  // words, case ignored, variants separated by |) or a regular expression. Applied to the text of every answer.
  function replacementList() {
    return h('div', {},
      // Always visible, not a tooltip: what the list does with the other machines and what to keep in mind.
      h('p', { class: 'muted' }, config.hosts.length
        ? t('replacementsSync', { version: config.replacements_version, hosts: config.hosts.map((host) => host.name).join(', '), seconds: config.replacements_sync_interval_s })
        : t('replacementsAlone', { version: config.replacements_version })),
      draft.replacements.map((rule, index) => h('div', { class: 'row rule' },
        h('button', { class: 'small', title: t('up'), onclick: () => moveRule(index, -1) }, '↑'),
        h('button', { class: 'small', title: t('down'), onclick: () => moveRule(index, 1) }, '↓'),
        h('select', { onchange: (event) => changeRuleKind(rule, event.target.value) },
          ['words', 'pattern'].map((kind) => h('option', { value: kind, selected: kind === ruleKind(rule) }, t(kind === 'words' ? 'ruleWords' : 'rulePattern')))),
        ruleKind(rule) === 'words'
          ? h('input', { type: 'text', value: rule.variants.join(' | '), placeholder: 'Komm mit | Kommit', spellcheck: 'false', onchange: (event) => { rule.variants = event.target.value.split('|').map((variant) => variant.trim()).filter(Boolean) } })
          : h('input', { type: 'text', value: rule.pattern, placeholder: '(?i)\\bagent[ -]?org?\\b', spellcheck: 'false', onchange: (event) => { rule.pattern = event.target.value } }),
        h('span', {}, '→'),
        h('input', { type: 'text', value: rule.replacement, placeholder: 'commit', spellcheck: 'false', onchange: (event) => { rule.replacement = event.target.value } }),
        h('button', { class: 'small', onclick: () => { draft.replacements.splice(index, 1); render() } }, t('remove')))),
      h('div', { class: 'actions' }, h('button', { class: 'small', onclick: () => { draft.replacements.push({ variants: [], replacement: '' }); render() } }, t('add'))),
      h('div', { class: 'fields' }, h('span'), check('replacements_in_prompt', t('replacementsInPrompt'))),
      h('h3', {}, t('replacementsProbe')),
      h('div', { class: 'row' },
        h('input', { type: 'text', class: 'grow', value: probe.text, placeholder: t('replacementsProbePlaceholder'), oninput: (event) => (probe.text = event.target.value) }),
        h('button', { class: 'small', onclick: tryReplacements }, t('replacementsTry'))),
      probe.result === null ? null : h('div', { class: 'transcript' }, probe.result))
  }

  const group = (title, hint, ...fields) => h('fieldset', {}, h('legend', {}, title), hint ? h('p', { class: 'muted' }, hint) : null, h('div', { class: 'fields' }, fields))

  // The form starts from what the service has, once per load: drawing it again (a moved or added entry, a
  // switch, the language) keeps what was changed until Save or Reload.
  function fillDraft() {
    for (const key of ['cpu_engine', 'gpu_engine', 'cpu_model', 'gpu_model', 'cpu_quality', 'gpu_quality', 'gpu_ttl_minutes', 'beam_size',
      'language', 'vad_filter', 'condition_on_previous_text', 'initial_prompt', 'num_speakers', 'headroom_mib',
      'host_probe_timeout_ms', 'host_timeout_s']) draft[key] = config[key]
    draft.auto_chain = structuredClone(config.auto_chain)
    draft.hosts = structuredClone(config.hosts)
    draft.replacements = structuredClone(config.replacements)
    draft.replacements_in_prompt = config.replacements_in_prompt
  }

  function render() {
    if (config === null) return
    replaceChildren(root,
      h('h2', {}, t('tabConfig')),
      h('p', { class: 'muted' }, t('configHint')),
      group(t('groupDevices'), t('groupDevicesHint'),
        h('label', {}, t('cpuEngine')), choose('cpu_engine', config.engines),
        h('label', {}, t('gpuEngine')), choose('gpu_engine', config.engines)),
      group('Whisper', t('groupWhisperHint'),
        h('label', {}, t('cpuModel')), choose('cpu_model', config.available_models, whisperLabel),
        h('label', {}, t('gpuModel')), choose('gpu_model', config.available_models, whisperLabel),
        h('label', {}, t('beam')), number('beam_size'),
        h('label', {}, t('prompt')), text('initial_prompt'),
        h('span'), check('vad_filter', t('vad')),
        h('span'), check('condition_on_previous_text', t('previous'))),
      group('Parakeet', t('groupParakeetHint'),
        h('label', {}, t('cpuQuality')), choose('cpu_quality', config.parakeet_qualities, parakeetLabel),
        h('label', {}, t('gpuQuality')), choose('gpu_quality', config.parakeet_qualities, parakeetLabel)),
      h('fieldset', {}, h('legend', {}, t('groupHosts')), h('p', { class: 'muted' }, t('groupHostsHint')), hostList()),
      h('fieldset', {}, h('legend', {}, t('groupAuto')), h('p', { class: 'muted' }, t('groupAutoHint')), autoList()),
      h('fieldset', {}, h('legend', {}, t('groupReplacements')), h('p', { class: 'muted' }, t('groupReplacementsHint')), replacementList()),
      group(t('groupGeneral'), '',
        h('label', {}, t('languageField')), text('language'),
        h('label', {}, t('ttl')), number('gpu_ttl_minutes'),
        h('label', {}, t('speakers')), number('num_speakers'),
        h('label', {}, t('headroom')), number('headroom_mib')),
      h('div', { class: 'actions' },
        h('button', { class: 'primary', onclick: save, disabled: missingHosts().length > 0 }, t('save')),
        missingHosts().length > 0 ? h('span', { class: 'status busy' }, t('hostMissing', { names: missingHosts().join(', ') })) : null,
        h('button', { onclick: load }, t('reload'))),
    )
  }

  return { root, load, render }
}
