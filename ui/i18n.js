// The texts of the page in German and English; the language follows the browser until it is switched.
const TEXTS = {
  de: {
    language: 'English', themeLight: 'Hell', themeDark: 'Dunkel', themeAuto: 'Automatisch',
    token: 'Token', needsToken: 'Dafür braucht die Seite das Token der STT-Suite: oben rechts bei „Token“ eintragen. Es steht auf dem Rechner der STT-Suite in der Datei „token“ in ihrem Konfigurationsordner.',
    tokenWrong: 'Das eingetragene Token gehört nicht zu dieser STT-Suite: oben rechts bei „Token“ das richtige eintragen (Datei „token“ im Konfigurationsordner der STT-Suite).',
    tokenKept: 'Token gespeichert (in diesem Browser).', tokenCleared: 'Token entfernt.',
    tabCatalog: 'Engines', tabConfig: 'Konfiguration', tabTest: 'Probe',
    up: 'Nach oben', down: 'Nach unten', add: 'Hinzufügen', remove: 'Entfernen',
    reload: 'Neu laden', save: 'Speichern', saved: 'Gespeichert: {changed}.', nothingChanged: 'Nichts geändert.',
    catalogHint: 'Jedes Modell mit dem, was gerade im Speicher liegt, und dem freien Grafikspeicher, den eine Karte dafür braucht. Das CPU-Modell bleibt geladen; das GPU-Modell lädt eine Anfrage mit device=cuda auf die Karte mit dem meisten freien Speicher und gibt sie nach der Leerlaufzeit wieder frei. Ein Modell, das nirgends passt, wird gar nicht erst geladen. Der Burn-in misst den Bedarf auf dem Rechner seines Abschnitts und ersetzt die Schätzung.',
    memoryNeeded: 'Bedarf auf der Karte (MiB)', source: 'Quelle', measured: 'gemessen', estimate: 'Schätzung',
    release: 'Freigeben', releaseAll: 'Alle freigeben', busyRelease: 'gibt frei …',
    burnIn: 'Burn-in', burnInConfirm: 'Burn-in für {engine} {model}: Ein geladenes GPU-Modell wird freigegeben, dieses Modell wird auf die Karte mit dem meisten freien Speicher geladen, transkribiert die mitgelieferte Aufnahme (gut eine Minute Sprache) und wird danach wieder freigegeben. Die gemessene Spitze ersetzt seinen Bedarf. Andere Programme, die währenddessen auf derselben Karte Speicher belegen, verfälschen die Zahl.',
    burnInStarting: 'Burn-in {engine} {model}: startet …', burnInRunning: 'Burn-in {engine} {model}: Spitze bisher {peak} MiB', burnInDone: 'Burn-in {engine} {model} fertig: {peak} MiB als Speicherbudget eingetragen.',
    headroom: 'Aufschlag je Engine bei der Kartenwahl (MiB)',
    engine: 'Engine', model: 'Modell', state: 'Zustand',
    cpu: 'CPU', gpu: 'GPU', loaded: 'geladen', idle: 'leer', busy: 'arbeitet',
    cardOf: 'Karte {index} (Worker {pid})', ttlLeft: 'Freigabe in {time}', ttlOff: 'keine automatische Freigabe',
    unloaded: 'Freigegeben: {what}.', nothingLoaded: 'Es war nichts geladen.',
    gpuBusy: 'Auf der GPU läuft gerade eine Transkription.', force: 'Trotzdem beenden',
    configHint: 'Die Einstellungen gelten sofort und bleiben nach einem Neustart erhalten; die Umgebungsvariablen (.env) geben nur die ersten Vorgaben. Jedes Gerät hat seine eigene Engine, jede Mischung ist möglich. Eine Anfrage kann Engine, Modell und Sprache selbst wählen.',
    groupDevices: 'Engine je Gerät', groupDevicesHint: 'whisper oder parakeet, für CPU und GPU unabhängig.',
    groupWhisperHint: 'Modellgrößen von tiny bis large-v3; die Zahl ist der freie Grafikspeicher, den eine Karte für die Größe braucht.',
    groupParakeetHint: 'Ein Modell, wählbar ist die Genauigkeit: fp32 (voll) oder int8 (kleiner, mehr Wortfehler).',
    groupGeneral: 'Allgemein', needsFree: '{mib} MiB frei', cpuAlways: 'CPU, nimmt immer', groupAuto: 'Automatik (device=auto)', groupAutoHint: 'Die Reihenfolge, die die Automatik von oben nach unten durchgeht: der erste Eintrag, dessen Modell schon geladen ist und der gerade kann, transkribiert. Ein Eintrag davor, dessen Modell nicht geladen ist, wird für diese Aufnahme übergangen und im Hintergrund für die nächste geladen; ist nichts geladen, lädt die Automatik von oben nach unten und wartet. Auf der GPU entscheidet der freie Grafikspeicher (die Zahl rechts), die CPU nimmt immer, danach kommt nichts mehr. Einträge lassen sich ausschalten, verschieben und ändern; endet die Liste ohne CPU, kann die Automatik mit 503 enden.',
    cpuEngine: 'Engine auf der CPU', gpuEngine: 'Engine auf der GPU',
    cpuModel: 'Modell auf der CPU', gpuModel: 'Modell auf der GPU', cpuQuality: 'Genauigkeit auf der CPU', gpuQuality: 'Genauigkeit auf der GPU',
    ttl: 'Leerlaufzeit des GPU-Modells (Minuten, 0 = nie)', beam: 'Beam-Größe (1–20)', languageField: 'Sprache (Kürzel, zum Beispiel de; auto = erkennen)',
    vad: 'Pausen herausfiltern (VAD)', previous: 'Vorherigen Text als Zusammenhang nutzen', prompt: 'Anfangstext (auto = eingebauter je Sprache, leer = aus, sonst wörtlich)', speakers: 'Sprecheranzahl bei Sprechererkennung (0 = erkennen)',
    testHint: 'Eine Aufnahme oder Datei transkribieren, auf dem gewählten Gerät und mit der gewählten Engine. Ein Fehler 503 heißt: die GPU hat für das Modell keinen Platz; mit Automatik geht es die eingestellte Liste weiter.',
    fileField: 'Audio', chooseFile: 'Datei wählen', field_device: 'Gerät', field_engine: 'Engine', field_model: 'Whisper-Modell', field_quality: 'Parakeet-Genauigkeit', field_language: 'Sprache', field_language_probability: 'Sicherheit der Spracherkennung (0–1)', field_time: 'Dauer (s)', field_speakers: 'Sprecher', field_diarize_time: 'Dauer der Sprechererkennung (s)', field_diarize_error: 'Fehler der Sprechererkennung', record: 'Aufnehmen', stopRecording: 'Aufnahme beenden', micOnGpu: 'Ein Modell liegt auf der GPU.', recorded: 'Aufnahme bereit.', noMicrophone: 'Das Mikrofon ist hier nicht erreichbar (nur über HTTPS oder localhost).',
    deviceField: 'Gerät', engineField: 'Engine nur für diese Probe', device_cpu: 'CPU', device_cuda: 'GPU', device_auto: 'Automatik (die Liste aus der Konfiguration)', asConfigured: 'wie eingestellt', modelOverride: 'Whisper-Modell nur für diese Probe', qualityOverride: 'Parakeet-Genauigkeit nur für diese Probe', fallbackUsed: 'Nicht möglich gewesen (Rückfall)', diarize: 'Sprecher unterscheiden', transcribe: 'Transkribieren', working: 'läuft …', noAudio: 'Erst eine Datei wählen oder aufnehmen.',
    transcript: 'Text', speakersText: 'Text mit Sprechern', result: 'Ergebnis',
    gpuUnavailable: 'Nichts konnte die Aufnahme übernehmen (GPU ohne Platz oder Rechner nicht erreichbar). Wähle die CPU oder eine Automatik-Liste, die mit der CPU endet.',
    field_host: 'Rechner, der transkribiert hat',
    groupHosts: 'Rechner', hostName: 'Name',
    groupHostsHint: 'Andere Rechner, auf denen dieselbe STT-Suite läuft. Die Token-Datei ist der Pfad IM CONTAINER dieser Suite (zum Beispiel /stt-token/aragon.token), nicht auf deinem Rechner; sie enthält das Token der Suite dort. Die Automatik-Liste kann Einträge auf diese Rechner legen: ist einer aus oder lehnt ab, geht es mit dem nächsten Eintrag weiter.',
    hostProbe: 'Wartezeit auf einen Rechner, ob er da ist (ms)', hostTimeout: 'Wartezeit auf die Transkription eines Rechners (s)',
    hostMissing: 'Speichern geht nicht: die Automatik-Liste nutzt einen Rechner, den es oben nicht mehr gibt: {names}. Rechner wieder eintragen oder den Eintrag der Liste ändern.',
    groupReplacements: 'Ersetzungen', ruleWords: 'Wörter', rulePattern: 'Regulärer Ausdruck',
    groupReplacementsHint: 'Was die Erkennung falsch versteht, vor allem Namen. Die Regeln gehen von oben nach unten über den Text jeder Antwort (auch über die Sprecher-Fassung); eine Anfrage mit replace=0 bekommt den Text, wie ihn die Engine schrieb. Wörter: ganze Wörter, Groß- und Kleinschreibung egal, mehrere Varianten mit | trennen, beliebig viele Leerzeichen zwischen den Wörtern einer Variante. Regulärer Ausdruck: Python-Syntax (re), zum Beispiel (?i) für Groß- und Kleinschreibung egal.',
    replacementsInPrompt: 'Die geschriebenen Wörter auch an den Anfangstext von Whisper anhängen (die Engine trifft sie dann öfter selbst; wirkt nicht bei Parakeet)',
    replacementsSync: 'Version {version} der Liste. Sie gleicht sich selbst mit {hosts} ab (alle {seconds} s): die zuletzt geänderte Liste gilt auf allen Rechnern. Ändere sie nicht auf zwei Rechnern gleichzeitig, sonst geht eine der beiden Änderungen verloren.',
    replacementsAlone: 'Version {version} der Liste. Unter „Rechner“ ist keiner eingetragen: es wird nichts abgeglichen.',
    replacementsProbe: 'Ausprobieren', replacementsProbePlaceholder: 'Ein Satz, wie die Erkennung ihn schreiben könnte', replacementsTry: 'Durch die Liste schicken',
    hostDecides: 'Platz prüft {host} selbst', burnInOn: 'Auf dem Rechner {host}:',
    releaseAllHint: 'Gibt nur die Modelle von {machine} frei.', reachable: 'erreichbar', unreachable: 'nicht erreichbar',
  },
  en: {
    language: 'Deutsch', themeLight: 'Light', themeDark: 'Dark', themeAuto: 'Automatic',
    token: 'Token', needsToken: 'This needs the token of the STT-Suite: enter it at Token, top right. It is on the STT-Suite\'s machine, in the file "token" in its configuration folder.',
    tokenWrong: 'The token entered does not belong to this STT-Suite: enter the right one at Token, top right (the file "token" in the STT-Suite\'s configuration folder).',
    tokenKept: 'Token saved (in this browser).', tokenCleared: 'Token removed.',
    tabCatalog: 'Engines', tabConfig: 'Configuration', tabTest: 'Test',
    up: 'Move up', down: 'Move down', add: 'Add', remove: 'Remove',
    reload: 'Reload', save: 'Save', saved: 'Saved: {changed}.', nothingChanged: 'Nothing changed.',
    catalogHint: 'Every model with what is in memory right now and the free graphics memory a card needs for it. The CPU model stays loaded; a request with device=cuda loads the GPU model onto the card with the most free memory and it is released after the idle time. A model that fits nowhere is not loaded at all. The burn-in measures the need on the machine of its section and replaces the estimate.',
    memoryNeeded: 'Needed on a card (MiB)', source: 'Source', measured: 'measured', estimate: 'estimate',
    release: 'Release', releaseAll: 'Release all', busyRelease: 'releasing …',
    burnIn: 'Burn-in', burnInConfirm: 'Burn-in of {engine} {model}: a loaded GPU model is released, this model is loaded onto the card with the most free memory, transcribes the recording that comes with the service (a good minute of speech) and is released afterwards. The measured peak replaces its need. Other programs taking memory on the same card meanwhile falsify the number.',
    burnInStarting: 'Burn-in {engine} {model}: starting …', burnInRunning: 'Burn-in {engine} {model}: peak so far {peak} MiB', burnInDone: 'Burn-in {engine} {model} done: {peak} MiB entered as the memory budget.',
    headroom: 'Margin per engine when a card is chosen (MiB)',
    engine: 'Engine', model: 'Model', state: 'State',
    cpu: 'CPU', gpu: 'GPU', loaded: 'loaded', idle: 'empty', busy: 'working',
    cardOf: 'Card {index} (worker {pid})', ttlLeft: 'released in {time}', ttlOff: 'no automatic release',
    unloaded: 'Released: {what}.', nothingLoaded: 'Nothing was loaded.',
    gpuBusy: 'A transcription is running on the GPU right now.', force: 'End it anyway',
    configHint: 'The settings apply at once and survive a restart; the environment variables (.env) only give the first defaults. Each device has an engine of its own, any mix works. A request can choose engine, model and language itself.',
    groupDevices: 'Engine per device', groupDevicesHint: 'whisper or parakeet, independent for the CPU and the GPU.',
    groupWhisperHint: 'Model sizes from tiny to large-v3; the number is the free graphics memory a card needs for the size.',
    groupParakeetHint: 'One model, the precision is the choice: fp32 (full) or int8 (smaller, more word errors).',
    groupGeneral: 'General', needsFree: '{mib} MiB free', cpuAlways: 'CPU, always takes it', groupAuto: 'Automatic (device=auto)', groupAutoHint: 'The order the automatic mode goes through from the top: the first entry whose model is already loaded and that can now transcribes. An entry in front of it whose model is not loaded is passed over for this recording and loaded in the background for the next; if nothing is loaded, the automatic mode loads from the top down and waits. On the GPU the free graphics memory decides (the number on the right), the CPU always takes it, nothing comes after. Entries can be switched off, moved and changed; if the list ends without the CPU, the automatic mode can end with 503.',
    cpuEngine: 'Engine on the CPU', gpuEngine: 'Engine on the GPU',
    cpuModel: 'Model on the CPU', gpuModel: 'Model on the GPU', cpuQuality: 'Precision on the CPU', gpuQuality: 'Precision on the GPU',
    ttl: 'Idle time of the GPU model (minutes, 0 = never)', beam: 'Beam size (1–20)', languageField: 'Language (code, for example en; auto = detect)',
    vad: 'Filter out pauses (VAD)', previous: 'Use the previous text as context', prompt: 'Initial text (auto = built-in per language, empty = off, otherwise verbatim)', speakers: 'Number of speakers for speaker labels (0 = detect)',
    testHint: 'Transcribe a recording or a file on the chosen device with the chosen engine. An error 503 means the GPU has no room for the model; with Automatic it goes on down the configured list.',
    fileField: 'Audio', chooseFile: 'Choose file', field_device: 'Device', field_engine: 'Engine', field_model: 'Whisper model', field_quality: 'Parakeet precision', field_language: 'Language', field_language_probability: 'Confidence of the language detection (0–1)', field_time: 'Duration (s)', field_speakers: 'Speakers', field_diarize_time: 'Duration of the speaker labels (s)', field_diarize_error: 'Speaker label error', record: 'Record', stopRecording: 'Stop recording', micOnGpu: 'A model is on the GPU.', recorded: 'Recording ready.', noMicrophone: 'The microphone is not reachable here (only over HTTPS or localhost).',
    deviceField: 'Device', engineField: 'Engine for this test only', device_cpu: 'CPU', device_cuda: 'GPU', device_auto: 'Automatic (the list from the configuration)', asConfigured: 'as configured', modelOverride: 'Whisper model for this test only', qualityOverride: 'Parakeet precision for this test only', fallbackUsed: 'Not possible (fallback)', diarize: 'Tell speakers apart', transcribe: 'Transcribe', working: 'working …', noAudio: 'Choose a file or record first.',
    transcript: 'Text', speakersText: 'Text with speakers', result: 'Result',
    gpuUnavailable: 'Nothing could take the recording (the GPU has no room or a machine is not reachable). Choose the CPU or an automatic list that ends with the CPU.',
    field_host: 'Machine that transcribed',
    groupHosts: 'Machines', hostName: 'Name',
    groupHostsHint: 'Other machines running the same STT-Suite. The token file is the path INSIDE THE CONTAINER of this suite (for example /stt-token/aragon.token), not on your machine; it holds the token of the suite there. The automatic list can put entries on these machines: if one is off or refuses, the next entry is tried.',
    hostProbe: 'Wait for a machine to show it is there (ms)', hostTimeout: 'Wait for a machine\'s transcription (s)',
    hostMissing: 'Saving is off: the automatic list uses a machine that is gone from the list above: {names}. Add the machine again or change the entry of the list.',
    groupReplacements: 'Replacements', ruleWords: 'Words', rulePattern: 'Regular expression',
    groupReplacementsHint: 'What the recognition gets wrong, names above all. The rules go over the text of every answer from the top down (the speaker version too); a request with replace=0 gets the text as the engine wrote it. Words: whole words, case ignored, several variants separated by |, any number of spaces between the words of a variant. Regular expression: Python syntax (re), for example (?i) for case ignored.',
    replacementsInPrompt: 'Also append the written words to Whisper\'s initial prompt (the engine then gets them right by itself more often; has no effect on Parakeet)',
    replacementsSync: 'Version {version} of the list. It synchronises itself with {hosts} (every {seconds} s): the list changed last counts on all machines. Do not change it on two machines at the same time, or one of the two changes is lost.',
    replacementsAlone: 'Version {version} of the list. No machine is entered under "Machines": nothing is synchronised.',
    replacementsProbe: 'Try it out', replacementsProbePlaceholder: 'A sentence as the recognition might write it', replacementsTry: 'Send it through the list',
    hostDecides: '{host} checks the room itself', burnInOn: 'On the machine {host}:',
    releaseAllHint: 'Releases only the models of {machine}.', reachable: 'reachable', unreachable: 'not reachable',
  },
}

const STORAGE_KEY = 'stt-suite-language'
let language = localStorage.getItem(STORAGE_KEY) ?? (navigator.language.startsWith('de') ? 'de' : 'en')
const listeners = []

export function currentLanguage() { return language }
export function onLanguageChange(listener) { listeners.push(listener) }
export function toggleLanguage() {
  language = language === 'de' ? 'en' : 'de'
  localStorage.setItem(STORAGE_KEY, language)
  document.documentElement.lang = language
  listeners.forEach((listener) => listener())
}
export function t(key, values = {}) {
  const text = TEXTS[language][key] ?? TEXTS.en[key] ?? key
  return text.replace(/\{(\w+)\}/g, (_, name) => String(values[name] ?? ''))
}
