# STT-Suite

Spracherkennung als kleiner HTTP-Dienst in Docker, auf Basis von
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) und NVIDIA
[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). Ein laufender Container bedient alle
Programme auf dem Rechner – [AIfred Intelligence](https://github.com/Peuqui/AIfred-Intelligence)
und [Agent-Orc](https://github.com/Peuqui/Agent-Orc) nutzen ihn für die Spracheingabe.

STT-Suite ist die eine Hälfte eines Paars: Sie hört zu, [TTS-Suite](https://github.com/Peuqui/TTS-Suite)
spricht. Beide sind eigene Dienste, die jedes Programm mit wenigen HTTP-Aufrufen nutzen kann, und
keiner hängt von den Programmen ab, die ihn nutzen. Sie teilen Konventionen: ein `GET /health` bei
jedem Dienst, Fehler als JSON und eine README auf Deutsch und auf Englisch. (Der Docker-Container
heißt `stt-suite`.)

[English version](README.md)

- **Zwei Engines, jede Mischung je Gerät:** Whisper (eine Größe von `tiny` bis `large-v3`) oder Parakeet (fp32 oder int8),
  für die CPU und für die GPU unabhängig eingestellt: Parakeet int8 auf der CPU und Whisper large-v3 auf der GPU geht ebenso wie
  andersherum. Eine Anfrage kann Engine, Modell und Genauigkeit überschreiben.
- **CPU und GPU, pro Anfrage gewählt.** Das CPU-Modell bleibt dauerhaft geladen (keine
  Ladezeit, kein VRAM). Das GPU-Modell wird bei Bedarf auf die Karte mit dem meisten freien
  VRAM geladen und nach einer einstellbaren Leerlaufzeit wieder freigegeben.
- **Genau das Modell, das du gewählt hast.** `device=cuda` lädt das eingestellte GPU-Modell oder antwortet mit `503`, wenn keine
  Karte den dafür nötigen freien VRAM hat (`vram_mib.json`); es wird nichts still ersetzt.
- **`device=auto` für einen Rückfall, den du verlangst:** geht eine Liste durch, die du einstellst (`auto_chain` in der
  Konfiguration, auf der Webseite unter Konfiguration: Einträge aus Gerät, Engine und Modell, die sich verschieben,
  ausschalten, ändern und hinzufügen lassen; zuerst das eingestellte GPU-Modell, dann das eingestellte CPU-Modell). Ein Eintrag
  hat `host`, `device`, `engine`, `model` und `enabled`; `host` ist `null` (dieser Rechner) oder der Name eines Rechners aus
  `hosts` (siehe unten). Die Anfrage nimmt der erste Eintrag, dessen Modell schon geladen ist: Ein Eintrag davor, dessen Modell
  es nicht ist (etwa weil der GPU-Worker nach der Leerlaufzeit beendet wurde), wird für diese Aufnahme übergangen, damit niemand
  aufs Laden wartet, und für die nächste im Hintergrund geladen, sobald diese transkribiert ist (der erste von ihnen, der sich laden lässt; auf einem anderen
  Rechner über dessen `POST /warm`). Ist kein Eintrag geladen, geht die Liste von oben durch und lädt unterwegs. Ob ein Eintrag
  laden kann, ergibt sich aus der Tabelle des VRAM-Bedarfs und einer `nvidia-smi`-Abfrage, ohne etwas probeweise zu laden, und
  bevor ein geladenes Modell losgelassen wird: Ein Modell, das sich nicht laden lässt, kostet nie das, das geladen ist. Die
  Antwort nennt, womit transkribiert wurde, und listet in `fallback`, was nicht konnte und warum, auch die Einträge, die wegen
  eines nicht geladenen Modells übergangen wurden. `device=cpu` und `device=cuda` laden und warten wie bisher.
- **Eine Tabelle des VRAM-Bedarfs, die du misst.** Die mitgelieferten Werte sind Schätzungen. Die Webseite (Reiter Engines) hat
  je Modell einen Burn-in-Knopf, wie bei der TTS-Suite: Er lädt das Modell auf eine GPU, transkribiert die mitgelieferte Aufnahme
  (gut eine Minute Sprache, länger als das längste Stück, das Parakeet einzeln abarbeitet) und nimmt den höchsten Anstieg des belegten
  Speichers; das Ergebnis ersetzt die Schätzung und liegt im Zustands-Volume. Ein Aufschlag (`headroom_mib`, Standard 256 MiB,
  Reiter Konfiguration) kommt zu jedem Bedarf dazu und bleibt auf der Karte frei; kleiner machen, wenn ein Modell knapp nicht mehr
  passt, oder die Liste zum nächstkleineren weitergehen lassen.
- **Optionale Sprechererkennung** mit pyannote, auf einer zweiten GPU, pro Anfrage.
- Eine Webseite unter `/` (leitet auf `/ui/`; Deutsch und Englisch, hell und dunkel, wie bei der TTS-Suite): die Modelle mit ihrem
  Zustand auf CPU und GPU, ihrem Bedarf und Knöpfen zum Freigeben und für den Burn-in, die Laufzeit-Konfiguration und eine Probe, die eine Datei oder eine
  Aufnahme vom Mikrofon auf dem gewählten Gerät transkribiert. Sie besteht aus HTML, CSS und JavaScript in `ui/` und nutzt
  dieselben HTTP-Aufrufe wie jeder andere Client.
- **Der Diktier-Knopf für jedes Programm, das Sprache aufnimmt.** Das Logo der STT-Suite als rundes Abzeichen mit seinen drei
  Zuständen (bereit, nimmt Sprache auf, transkribiert) und dem kleinen GPU-Zeichen, in `ui/badge/` (`badge.svg`, `badge.css`;
  die Farben sind CSS-Variablen, die ein Programm setzt). Das ist die eine Quelle: `python3 scripts/sync_ui.py` verteilt sie (und den
  Lautsprecher-Knopf der TTS-Suite) an die Programme aus `scripts/ui-consumers.json` (die Datei nennt auch, wer den Dienst nutzt),
  `--check` zeigt, wo eine Kopie veraltet ist. Ein Programm, das sie als Bilddateien braucht (Tray-Symbol, Programm-Icon),
  bekommt sie von `scripts/render_badge_icons.py` (Chrome und Pillow).

## Voraussetzungen

- Docker mit Compose
- Für die GPU: eine NVIDIA-Karte und das NVIDIA Container Toolkit
- Nur für die Sprechererkennung: ein Hugging-Face-Token mit Zugriff auf die pyannote-Modelle,
  abgelegt in `~/.cache/huggingface/token` (z. B. per `huggingface-cli login`)

Die Compose-Datei bindet `~/.cache/huggingface` schreibgeschützt ein und liest das Token von
dort. Ohne Token-Datei funktioniert alles außer der Sprechererkennung wie gewohnt; das Token
lässt sich jederzeit nachtragen, danach den Container neu starten.

## Start

```
git clone https://github.com/Peuqui/STT-Suite.git && cd STT-Suite
docker compose up -d --build
curl http://localhost:5080/health
```

Ohne NVIDIA-Grafikkarte, oder ohne deren Treiber in Docker, bricht die Basisdatei mit „could not select device
driver "nvidia"“ ab: Die CPU-Datei dazunehmen, `docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build`
(sie nimmt die GPU-Reservierung weg).

Der Dienst hört auf Port **5080**, standardmäßig nur auf `127.0.0.1` (für andere Rechner siehe [Sicherheit](#sicherheit)).
Der Container teilt sich das Netz mit dem Rechner (`network_mode: host`), damit der Dienst sieht, von welcher Adresse eine
Anfrage kommt. Die Modelle liegen im Docker-Volume `stt_suite_models` und überstehen einen Neubau. Der Container startet mit Docker neu (`restart: unless-stopped`).

Verliert der Container die GPU, die er beim Start erreichte (etwa nachdem Windows aus dem Ruhezustand aufgewacht ist: `nvidia-smi` schlägt dann fehl), beantwortet er die Anfrage ohne GPU (503 bzw. nächster Eintrag der Automatik-Liste) und startet sich neu, damit Docker dem neuen Container den GPU-Zugang wieder einrichtet. Eine GPU, die beim Start nicht erreichbar war, löst keinen Neustart aus.

## API

| Methode | Pfad | Zweck |
|---|---|---|
| POST | `/transcribe` | Audiodatei transkribieren (Multipart-Formular, siehe unten) |
| GET | `/health` | Bereitschaft: `machine` (der Name dieses Rechners, der Hostname; auch in `/status`), `version` (die Version der Suite, aus der Datei `VERSION`; auch in `/status`, die Weboberfläche zeigt sie in der Kopfzeile), `status`, `model_loaded`, geladene Modelle je Gerät (`gpu_loaded` ist erst wahr, wenn der GPU-Worker bereit zum Transkribieren ist, nicht solange er noch lädt; `cpu_engine`/`cpu_model` und `gpu_engine`/`gpu_model` nennen das Modell im Speicher, sonst das eingestellte, das Modell als `large-v3` oder `parakeet-fp32`), `gpu_busy`, `gpu_ttl_remaining_seconds` (null: kein GPU-Worker oder er läuft nie ab; ein laufender Auftrag hält die ganze Leerlaufzeit; ebenso in `/status`) |
| GET | `/status` | Ausführlicher Status und die vollständige Laufzeit-Konfiguration. `gpu_workers`: die GPU-Worker, auf denen ein Diktat laufen kann, `[{"host", "engine", "model", "busy", "ttl_remaining_seconds"}]`: zuerst der dieses Rechners (`host` = `machine`), dann je Rechner aus `hosts`, den ein eingeschalteter `cuda`-Eintrag von `auto_chain` benutzt und dessen `GET /health` einen geladenen GPU-Worker zeigt (ein Rechner, der nicht antwortet, fehlt). `gpu_loaded` und die übrigen Felder bleiben die dieses Rechners |
| GET/POST | `/config` | Laufzeit-Konfiguration lesen oder ändern (JSON) |
| POST | `/replacements/sync` | Holt die Ersetzungsliste der Rechner aus `hosts` jetzt und übernimmt die neuere; antwortet `{"replacements_version"}`. Eine Suite, deren Liste eben geändert wurde, bittet damit die anderen. Braucht das Token |
| POST | `/replace` | Ein Text durch eine Ersetzungsliste, ohne etwas zu ändern: JSON `{"text", "replacements"}` (der zu probierende Entwurf; ohne ihn: die gespeicherte Liste) antwortet `{"text"}`; `400` bei einer ungültigen Liste. Siehe [Ersetzungen](#ersetzungen) |
| GET | `/hosts` | Die Rechner aus `hosts` und ob ihre Suite antwortet, parallel gefragt (Grenze `host_probe_timeout_ms`): `{"hosts": [{"name", "url", "reachable", "error", "health"}]}`, `health` ist das `GET /health` der Gegenseite, `error` der Grund, wenn sie nicht antwortet |
| GET | `/hosts/<name>/engines`, `/hosts/<name>/burn-in` | Das `GET /engines` bzw. `GET /burn-in` der Suite des Rechners `<name>` (aus `hosts`), durchgereicht; die Wartezeit ist `host_probe_timeout_ms`. Unbekannter Name: `404` `unknown_host`; Rechner nicht erreichbar: `502` `host_unreachable` mit Grund |
| POST | `/hosts/<name>/burn-in` | Startet den Burn-in auf der Suite jenes Rechners (JSON `{"engine", "model"}`). Verändert etwas, braucht also das Token dieses Dienstes auch auf Loopback. Eine Ablehnung der Gegenseite (`409` `burn_in_running`, `409` `gpu_busy`, `400` …) kommt mit ihrem Status und Körper zurück |
| GET | `/engines` | Jedes Modell jeder Engine: `engine`, `model`, `loaded_on` (Geräte), `needed_mib` (was eine Karte frei haben muss: Bedarf plus Aufschlag), `measured` (per Burn-in gemessen, sonst Schätzung). Wie der Katalog der TTS-Suite |
| POST | `/warm` | Ein Modell auf diesem Rechner ohne Aufnahme laden, damit die nächste es bereit findet. JSON `{"device": "cpu" \| "cuda", "engine", "model", "quality"}`, die letzten drei wie bei `/transcribe` (weggelassen: der eingestellte Wert des Geräts). Antwortet `200` `{"loaded": {"engine", "model"}}`, wenn das Modell im Speicher ist, `503` mit Grund, wenn es jetzt nicht geladen werden kann (dieselben Regeln wie bei einer Aufnahme: kein Platz, ein großes Modell lädt, ein Burn-in), `400` bei falscher Eingabe. Die Suite eines anderen Rechners ruft es aus ihrem Gang durch die Automatik-Liste auf; dieselben Zugriffsregeln wie `/transcribe` |
| POST | `/unload` | Die CPU-Modelle entladen (die GPU-Worker: `/gpu/release`) |
| GET | `/gpu/holders` | Die GPU-Worker, die laufen (auch einer, der noch lädt, er hält seine Karte schon): `item`, `gpu_uuids` (die Karte, auf der er gestartet wurde), `memory_mib` (was der Worker jetzt auf seiner Karte belegt, samt CUDA-Kontext), `busy` |
| POST | `/gpu/release` | JSON `{"items": ["gpu-worker", "diarize-worker"] \| "all", "force": false, "reason": "…"}`. Ein Ergebnis je Element: `released` (der Prozess ist nachweislich beendet), `not_running`, `busy` (ohne force in Ruhe gelassen), `failed`. `200`, `409` wenn eines beschäftigt ist, `500` wenn eines gescheitert ist. Mit `force` erfährt eine laufende Transkription den Grund und gilt als „GPU nicht verfügbar“: mit `device=auto` läuft sie auf der CPU weiter, mit `device=cuda` antwortet sie `503` mit dem Grund. Die gemeinsame Freigabe-Schnittstelle der Suiten, genutzt von [GPU-Orc](https://github.com/Peuqui/GPU-Orc) |
| POST, GET | `/burn-in` | `POST` mit JSON `{"engine", "model"}` startet im Hintergrund die Messung eines Modells, `202`; `GET` zeigt den Stand (`running`, `engine`, `model`, `peak_mib`, `error`). `409` (`burn_in_running`, `gpu_busy`), solange eine läuft oder die GPU transkribiert. Wie bei der TTS-Suite |
| GET | `/`, `/ui/` | Webseite: Engines, Konfiguration, Probe |

`POST /transcribe` erwartet ein Multipart-Formular:

| Feld | Bedeutung |
|---|---|
| `file` | Audiodatei (WAV, MP3, M4A, OGG, FLAC, WebM) |
| `device` | `cpu` (Standard), `cuda` oder `auto` (die Rückfall-Liste oben) |
| `language` | Sprachcode wie `de` oder `en`; Standard aus der Konfiguration |
| `diarize` | `1`, um Sprecher zu kennzeichnen (Standard: aus) |
| `num_speakers` | Optionaler Hinweis, wenn die Sprecherzahl bekannt ist |
| `speech_span` | `1`, um `speech_start` und `speech_end` in der Antwort zu erhalten: Sekunden ab Beginn der Aufnahme bis zum Anfang des ersten und zum Ende des letzten erkannten Worts (beide `null`, wenn kein Wort erkannt wurde); Standard: aus |
| `replace` | `0`, um den Text so zu erhalten, wie die Engine ihn schrieb, ohne die [Ersetzungsliste](#ersetzungen); Standard: an |
| `engine` | `whisper` oder `parakeet`; Standard die für das Gerät eingestellte Engine (`cpu_engine`, `gpu_engine`) |
| `model` | nur Whisper: eine Größe wie `medium`; Standard `cpu_model` bzw. `gpu_model`, je nach Gerät |
| `quality` | nur Parakeet: `fp32` oder `int8`; Standard `cpu_quality` bzw. `gpu_quality`, je nach Gerät |

Die Antwort ist JSON mit `text`, der benötigten Zeit, dem verwendeten Gerät und der Engine mit ihrem Modell (`model` bei
Whisper, `quality` bei Parakeet) und `host`, dem Rechner, der transkribiert hat (immer ein Name: für diesen Rechner der Hostname, `machine` in `/health`, sonst der Name aus `hosts`); nach einem Rückfall auch
`fallback`, die Liste dessen, was die Anfrage nicht übernehmen konnte, je mit `tried` (bei einem anderen Rechner mit dessen Namen
vorn) und `reason`. Fehler: `400` bei fehlender Datei oder ungültigem Wert, `503`, wenn kein Kandidat die Anfrage übernehmen kann
(die GPU hat keinen Platz oder ist mit einem anderen beschäftigt, ein anderer Rechner ist aus oder lehnt ab; `detail` nennt alle
Gründe), sonst `500`. Eine Ablehnung ist JSON `{"error": <Code>, "detail": <Text>}`,
wie bei der TTS-Suite; die Codes sind `bad_request`, `unauthorized` (`401`, siehe [Sicherheit](#sicherheit)), `unavailable`, `gpu_busy`,
`model_loading`, `burn_in_running`, `decode_failed` und `transcription_failed`.

```
curl -F file=@sprache.webm -F device=cuda http://localhost:5080/transcribe
```

## Aktualisieren von vor dem 22. November 2026

Jeder Eintrag einer gespeicherten `auto_chain` braucht jetzt ein `host` (`null` = dieser Rechner). Der Dienst bessert eine ältere
Liste nicht aus: Er bricht beim Start ab und sagt es; in der `config.json` des Zustands-Volumes an jedem Eintrag `"host": null`
ergänzen.

## Aktualisieren von vor dem 5. November 2026

Der Container läuft im Netz des Rechners statt hinter einem veröffentlichten Port, und `host.docker.internal` gibt es darin
nicht mehr: Setze in der `.env` `STT_GPU_ORC_URL=http://127.0.0.1:5070`. Ein Aufruf, der etwas ändert (`POST /config`,
`POST /burn-in`), braucht jetzt das Token, auch vom selben Rechner; ohne Token-Datei lehnt der Dienst ihn ab (siehe
[Sicherheit](#sicherheit)). Danach `docker compose up -d --build`.

## Aktualisieren von vor dem 12. Oktober 2026

Engine, Modell und Genauigkeit werden jetzt je Gerät eingestellt: Aus `STT_ENGINE` wurden `STT_CPU_ENGINE` und
`STT_GPU_ENGINE`, und `WHISPER_GPU_MIN_MODEL` entfällt (die GPU steigt nicht mehr von selbst ab; `device=auto` mit seiner Liste
tut das, wenn du es verlangst). Benenne die Variable in deiner `.env` um. Auch die Einstellungen des ganzen Dienstes haben das Präfix `WHISPER_` verloren: `WHISPER_GPU_TTL_MINUTES`, `WHISPER_LANGUAGE`, `WHISPER_EAGER_LOAD`, `WHISPER_GPU_RESULT_TIMEOUT_S` und `WHISPER_NUM_SPEAKERS` heißen jetzt `STT_GPU_TTL_MINUTES`, `STT_LANGUAGE`, `STT_EAGER_LOAD`, `STT_GPU_RESULT_TIMEOUT_S` und `STT_NUM_SPEAKERS` (was nur die Whisper-Engine betrifft, wie `WHISPER_MODEL`, behält den Namen). Im Zustands-Volume gespeicherte Einstellungen
(`/state/config.json`) tragen noch den alten Schlüssel `engine`, den der Dienst beim Start ablehnt: Ersetze ihn durch
`cpu_engine` und `gpu_engine` mit demselben Wert, oder lösche die Datei, um zur `.env` zurückzukehren. Auch Container, Image und Volumes wurden umbenannt: `whisper-stt` wurde zu `stt-suite`, `whisper_models` zu `stt_suite_models` und
`whisper_state` zu `stt_suite_state`. Entferne den alten Container (`docker rm -f whisper-stt`), starte den neuen einmal
(`docker compose up --no-start`, das legt die neuen Volumes an) und kopiere den Inhalt der beiden alten Volumes hinein (zum Beispiel
`docker run --rm -v whisper_models:/from:ro -v stt_suite_models:/to --entrypoint cp stt-suite -a /from/. /to/`), sonst werden die Modelle
neu geladen und die Einstellungen beginnen bei der `.env`. Eine frische Installation braucht nichts davon.

## Konfiguration

In `docker-compose.yml` oder als Umgebungsvariablen beim Start von Compose:

| Variable | Standard | Bedeutung |
|---|---|---|
| `WHISPER_MODEL` | `medium` | Modell auf der CPU (und GPU-Standard, wenn `WHISPER_GPU_MODEL` fehlt) |
| `WHISPER_CPU_MODEL` | `WHISPER_MODEL` | Modell auf der CPU |
| `WHISPER_GPU_MODEL` | `large-v3` | Whisper-Größe auf der GPU |
| `STT_GPU_TTL_MINUTES` | `30` | Leerlauf-Minuten, bis der GPU-Worker endet und sein VRAM frei wird; `0` behält ihn |
| `STT_GPU_PLACEMENT_LOCK` | nicht gesetzt | Sperrdatei (im Container, z. B. `/gpu-placement/placement.lock`, im Verzeichnis `STT_GPU_PLACEMENT_DIR` des Hosts, das dort eingehängt ist), die dieser Dienst und die TTS-Suite mit `flock` sperren, solange sie eine Karte wählen und darauf laden. Zwei gleichzeitig startende Dienste wählen dann nicht dieselbe Karte. Nicht gesetzt = aus; die Datei muss existieren und schreibbar sein |
| `STT_HOST` | `127.0.0.1` | Wo der Dienst lauscht. Eine andere Adresse (`0.0.0.0` für alle) lässt andere Rechner zu und verlangt das Token; ohne Token-Datei startet der Dienst dann nicht |
| `STT_PORT` | `5080` | Port des Dienstes (nicht 5052: Der Container teilt sich das Netz mit dem Rechner) |
| `STT_TOKEN_DIR` / `STT_TOKEN_FILE` | nicht gesetzt | Verzeichnis der Token-Datei auf dem Rechner (schreibgeschützt eingehängt unter `/stt-token`) und die Datei im Container, z. B. `~/.config/stt-suite` und `/stt-token/token`. Siehe [Sicherheit](#sicherheit) |
| `STT_GPU_ORC_URL` | nicht gesetzt | Der GPU-Orc dieses Rechners (`http://127.0.0.1:5070`; einer auf einer anderen Adresse braucht dazu `STT_GPU_ORC_DIR` und `STT_GPU_ORC_TOKEN_FILE`): Bevor ein Modell auf eine Karte geht, fragt die Suite `GET /loading` (über `gpu_orc_client.py`, eine Kopie des gemeinsamen Clients aus [GPU-Orc](https://github.com/Peuqui/GPU-Orc), `clients/python/`; Änderungen dort, nicht hier). Lädt ein großes Modell, hält jemand die Karten (`POST /hold`) oder kommt keine brauchbare Antwort, gilt die GPU als nicht verfügbar: `device=auto` geht weiter bis zur CPU, `device=cuda` antwortet `503` |
| `STT_LANGUAGE` | `de` | Standardsprache (`auto` erkennt sie) |
| `STT_EAGER_LOAD` | `1` | CPU-Modell beim Start laden |
| `STT_CONFIG_FILE` | `/state/config.json` | Ablage der über `/config` geänderten Einstellungen (Volume `stt_suite_state`). Die Umgebung liefert nur die ersten Standardwerte; sobald die Datei existiert, gilt sie. Zum Zurücksetzen löschen |
| `WHISPER_CPU_COMPUTE` / `WHISPER_GPU_COMPUTE` | `int8` / `float16` | Rechengenauigkeit |
| `DIARIZE_MODEL` | `pyannote/speaker-diarization-community-1` | Pipeline der Sprechererkennung |
| `STT_CPU_ENGINE` / `STT_GPU_ENGINE` | `whisper` / `whisper` | Engine auf CPU / GPU, wenn eine Anfrage keine nennt: `whisper` oder `parakeet` |
| `STT_CPU_QUALITY` / `STT_GPU_QUALITY` | `fp32` / `fp32` | Parakeet-Genauigkeit auf CPU / GPU, wenn eine Anfrage keine nennt: `fp32` oder `int8` |
| `PARAKEET_CHUNK_S` / `PARAKEET_MERGE_SILENCE_MS` | `60` / `5000` | Parakeet schneidet das Audio an Sprechpausen in Stücke von höchstens dieser Länge und fasst kürzere Pausen zusammen |
| `PARAKEET_BATCH` | `1` | So viele Stücke erkennt Parakeet auf einmal. Bei 1 braucht eine lange Aufnahme nicht mehr VRAM als ein Stück, und der Burn-in (mit einer Aufnahme von mindestens `PARAKEET_CHUNK_S`) misst genau diese Grenze; bei mehr wächst der Bedarf mit der Länge bis zum Vielfachen |
| `STT_VRAM_FILE` | `vram_mib.json` | Freier VRAM (MiB), den eine Karte braucht, bevor ein Modell darauf geladen wird, je Whisper-Größe und Parakeet-Genauigkeit: Schätzwerte, ersetzt durch das, was ein Burn-in gemessen hat |
| `STT_VRAM_MEASURED_FILE` | `/state/vram_measured.json` | Wo die gemessenen Werte liegen (Volume `stt_suite_state`); löschen, um zu den Schätzwerten zurückzukehren |
| `STT_HOST_PROBE_TIMEOUT_MS` | `300` | Erste Einstellung von `host_probe_timeout_ms`: so lange wartet die Suite auf `GET /health` eines anderen Rechners; ein ausgeschalteter antwortet nie, die kurze Grenze entscheidet das schnell (mindestens 50) |
| `STT_REPLACEMENTS_SYNC_INTERVAL_S` | `60` | Erste Einstellung von `replacements_sync_interval_s`: wie oft (s) die Suite die Rechner aus `hosts` nach ihrer [Ersetzungsliste](#ersetzungen) fragt (mindestens 5) |
| `STT_HOST_TIMEOUT_S` | wie `STT_GPU_RESULT_TIMEOUT_S` | Erste Einstellung von `host_timeout_s`: so lange darf ein anderer Rechner für die Transkription brauchen (mindestens 1) |
| `STT_HEADROOM_MIB` | `256` | Aufschlag: freier VRAM, der auf einer Karte über den Bedarf eines Modells hinaus bleibt; auch auf der Webseite einstellbar |
| `STT_MEMORY_LIMIT` | `16g` | Arbeitsspeicher, den der Container nutzen darf, ohne Swap obendrauf: Das CPU-Modell bleibt im RAM, statt in Pausen ausgelagert zu werden (das machte das erste Diktat nach einer Pause um Sekunden langsamer). Harte Grenze: Darüber beendet der Kernel einen Prozess im Container, also deutlich über dem Spitzenbedarf ansetzen |

Verfügbare Modelle: `tiny`, `base`, `small`, `medium`, `large-v3`.

## Welche Engine?

Gemessen an vier einminütigen Ausschnitten deutscher Hörbücher (verschiedene Sprecher);
Sekunden pro Minute Audio, weniger ist besser:

| Engine | Gerät | Zeit (s) |
|---|---|---|
| Parakeet fp32 | GPU (V100) | 0,25 |
| Whisper large-v3 | GPU | 2,0–3,7 |
| Parakeet int8 | CPU | 2,5–3,8 |
| Parakeet fp32 | CPU | 2,8–5,1 |
| Whisper medium | CPU | 12,5–22,7 |

Qualität, von Hand gelesen: Whisper large-v3 ist bei Namen und Grammatik am besten, hat aber
in einem Ausschnitt (wie auch Whisper medium) den halben Text ausgelassen. Parakeet fp32 kam
large-v3 nahe und hat nie etwas ausgelassen; int8 macht mehr Wortfehler (etwa auf dem Niveau
von Whisper medium). Parakeet kann 25 europäische Sprachen und erkennt die Sprache selbst —
für andere Sprachen Whisper nehmen.

Parakeet braucht kein Hugging-Face-Token; das Modell (≈3 GB, beide Qualitäten) wird beim
ersten Gebrauch ins Modell-Volume geladen.

## Sicherheit

Wie bei der TTS-Suite: Ein Aufrufer auf diesem Rechner (Loopback) transkribiert und fragt (jedes `GET`, dazu `/unload` und
`/gpu/release`) ohne Token. Ein Befehl, der etwas ändert (`POST /config`, `POST /burn-in`), braucht immer das Token, auch auf
diesem Rechner, denn jedes Programm dort erreicht localhost. Ein Aufrufer auf einem anderen Rechner braucht es für alles außer
der Webseite und `/health`. Das Token geht im Kopf `X-STT-Suite-Token` mit (nicht `Authorization`: Hinter einem Reverse-Proxy
mit eigener Anmeldung gehört der dem Proxy); auf der Webseite wird es einmal oben eingetragen und bleibt in diesem Browser.

Das Token anlegen (nur Python, nichts zu installieren) und in der `.env` eintragen:

```
python3 auth.py token ~/.config/stt-suite/token
```

```
STT_TOKEN_DIR=/home/<du>/.config/stt-suite
STT_TOKEN_FILE=/stt-token/token
```

Erst mit Token lässt sich der Dienst für andere Rechner öffnen: `STT_HOST=0.0.0.0` (oder eine bestimmte Adresse). Ohne Token
lehnt er das beim Start ab. Die Verbindung selbst ist unverschlüsselt; außerhalb eines vertrauenswürdigen Netzes gehört er hinter
einen Reverse-Proxy mit HTTPS.

## Andere Rechner

Die Automatik-Liste kann eine Aufnahme an dieselbe Suite auf einem anderen Rechner weiterreichen (etwa Aragon, wenn auf diesem
Rechner ein großes Modell den Grafikspeicher belegt). Die Einstellung `hosts` führt sie auf: `[{"name": "Aragon", "url":
"http://aragon:5080", "token_file": "/pfad/zum/token"}]` (die Token-Datei enthält das Token jenes Rechners, siehe
[Sicherheit](#sicherheit)). Ein Eintrag von `auto_chain` mit `"host": "Aragon"` geht dorthin: Die Suite fragt `GET /health`
(Grenze `host_probe_timeout_ms`), schickt die Aufnahme dann an `POST /transcribe` mit `device`, `engine` und `model` des Eintrags
und übernimmt die Antwort (Grenze `host_timeout_s`). Dieses `GET /health` geht je Rechner und Aufnahme einmal hinaus: Zuerst fragt es der Gang durch die Automatik-Liste, um zu sehen, ob das Modell des Eintrags dort geladen ist (siehe `device=auto` oben), und die Übergabe nimmt dieselbe Antwort; bei einem Rechner, der nicht antwortet, werden alle seine Einträge übergangen und keiner davon vorgeladen; ein dort nicht geladenes Modell lädt `POST /warm` im Hintergrund (Wartezeit `host_timeout_s`). Ist der Rechner aus, antwortet er nicht rechtzeitig oder mit etwas anderem
als `200`, geht die Liste mit dem nächsten Eintrag weiter. Ein Rechner, der auf `GET /health` gar nicht antwortet, wird in
derselben Anfrage nicht noch einmal gefragt: Seine übrigen Einträge fallen mit weg (einer, der antwortet, aber ablehnt, etwa mit
`503` bei voller Karte, behält sie). Die Sprechertrennung (`diarize=1`) und die Sprechspanne (`speech_span=1`) macht der Rechner, der transkribiert.
`device=cuda` und `device=cpu` meinen immer diesen Rechner. Auf der Webseite: Reiter Konfiguration, Abschnitt „Rechner“ (Name, Adresse, Token-Datei als Pfad im Container, die zwei Wartezeiten) und in der Automatik-Liste je Eintrag die Auswahl des Rechners; benutzt ein Eintrag einen Rechner, der oben fehlt, ist er markiert und Speichern ausgegraut. Reiter Engines: je Rechner ein gleich gebauter Abschnitt („Dieser Rechner“, dann die Namen aus `hosts`) mit erreichbar oder nicht (mit Grund und Adresse, `GET /hosts`, im selben Takt wie der Rest), dem Fortschritt eines Burn-ins und der Modelltabelle (Engine, Modell, Zustand, Bedarf, Quelle, Knöpfe); die Messung läuft auf dem jeweiligen Rechner. „Freigeben“ und „Alle freigeben“ gibt es nur im Abschnitt dieses Rechners; die Modelle eines anderen gibt dessen GPU-Orc frei. Ein Burn-in je Rechner genügt, nicht je Karte: Parakeet fp32 belegte gemessen 3720 MiB auf der 3090 Ti und 3714 MiB auf dem Mini. Reiter Probe: die Antwort nennt den Rechner und listet den Rückfall. Hintergrund und Plan: [docs/PLAN-ANDERE-RECHNER.de.md](docs/PLAN-ANDERE-RECHNER.de.md).

## Ersetzungen

Wörter, die die Erkennung falsch versteht, vor allem Namen (`Falscode` statt `VS Code`), korrigiert die Einstellung
`replacements`: eine Liste von Regeln, jede mit `replacement` (was stattdessen geschrieben wird) und entweder `variants`
(ganze Wörter, Groß- und Kleinschreibung egal, beliebig viel Leerraum zwischen den Wörtern einer Variante:
`{"variants": ["Komm mit", "Kommit"], "replacement": "commit"}`) oder `pattern` (ein regulärer Ausdruck in der Syntax von
Pythons `re`, für das, was Varianten nicht sagen können: `{"pattern": "(?i)\\bagent[ -]?org?\\b", "replacement": "Agent-Orc"}`).
Die Regeln gehen von oben nach unten über den Text, jede über das Ergebnis der vorigen; ein `$` oder ein Backslash im Ersatz
wird so geschrieben, wie er dasteht. Eine Regel mit keinem oder beiden von `variants` und `pattern`, eine leere Variante, ein
leeres Muster oder ein Muster, das kein regulärer Ausdruck ist, wird abgelehnt (`400`), ebenso eine gespeicherte Liste, die so
etwas enthält.

Die Liste geht über `text` und `text_speakers` jeder Antwort, die der Rechner selbst transkribiert hat, unmittelbar bevor sie
zurückgegeben wird. Was ein anderer Rechner aus `hosts` transkribiert hat, kommt so zurück, wie es ist, und wird unverändert
weitergegeben: Dieser Rechner hat seine eigene Liste angewendet, jeder Rechner ist also gleich eingerichtet (derselbe Code, dieselbe
Liste), in welche Richtung eine Aufnahme auch läuft. Das `replace` der Anfrage geht mit der Aufnahme mit, eine Anfrage mit `replace=0`
erhält den Text also auf jedem Rechner, wie die Engine ihn schrieb. (Ein Rechner ohne diese Funktion ignoriert es und liefert den
Rohtext.)
`POST /replace` probiert eine Liste an einem Text, ohne sie zu speichern. Die Einstellung `replacements_in_prompt` hängt die
Wörter, die die Regeln schreiben, auch an den Anfangstext von Whisper an, damit die Engine sie öfter selbst richtig trifft (wirkt
nicht bei Parakeet).
Die Liste hält sich auf den Rechnern aus `hosts` selbst gleich: jede Änderung über `/config` zählt `replacements_version` hoch, und
alle `replacements_sync_interval_s` Sekunden (erster Wert aus `STT_REPLACEMENTS_SYNC_INTERVAL_S`, Standard 60, mindestens 5) fragt die
Suite diese Rechner nach ihrer Liste, übernimmt die neuere (die höhere Version) und speichert sie. Eine Änderung kommt auch sofort
an: die geänderte Suite bittet jeden Rechner aus `hosts` (`POST /replacements/sync`, braucht das Token), die Liste jetzt zu holen;
die Runde holt nur einen Rechner nach, der aus war. Die Liste nicht auf zwei Rechnern gleichzeitig ändern: dann geht eine der beiden
Änderungen verloren (der Rechner, der weicht, schreibt es ins Log; bei gleicher Version gewinnt die Liste, die später sortiert,
damit beide am Ende gleich sind). Jede Suite muss die andere unter `hosts` führen (mit ihrer Token-Datei), auch wenn die
Automatik-Liste keinen ihrer Einträge nutzt.
Auf der Webseite: Reiter Konfiguration, Abschnitt „Ersetzungen“: eine Zeile je Regel (Wörter oder regulärer Ausdruck,
verschiebbar), der Schalter für den Anfangstext und ein Feld, mit dem man einen Text durch die Liste schickt, so wie sie im
Formular steht, noch vor dem Speichern.
[Mundwerk](https://github.com/Peuqui/Mundwerk) hatte diese Liste früher selbst und verlässt sich jetzt auf die der Suite.

## Fehlersuche

Antwortet der Dienst nicht mehr (nicht einmal `GET /health`), lässt man ihn zeigen, wo seine Threads stehen:

```
docker kill -s USR1 stt-suite
```

Der Python-Stack jedes Threads steht dann in `docker logs stt-suite`, auch wenn ein Thread die Interpreter-Sperre hält (geschrieben
von `faulthandler`, in C). Der Dienst läuft weiter; seine eigene Behandlung des Signals (gunicorn öffnet seine Log-Dateien neu)
läuft ebenfalls noch. Die beiden Kindprozesse (GPU-Worker, Diarisierungs-Worker) starten über die Startmethode `forkserver`, nie
per Fork: Ein Fork dieses Prozesses mit vielen Threads kann sich festfahren.

## Star History

![Star History](https://raw.githubusercontent.com/Peuqui/Traffic/main/data/STT-Suite/star-history.svg)

<sub>Täglich erhoben in [Peuqui/Traffic](https://github.com/Peuqui/Traffic), zusammen mit Aufrufen und Klonen. GitHub hat die Stargazer-API am 30.06.2026 auf Repo-Admins beschränkt, deshalb brauchen externe Diagramm-Dienste jetzt ein Token mit Schreibrechten.</sub>

## Lizenz

[PolyForm Noncommercial 1.0.0](LICENSE)
