# Nutzen erheben: eine Frage, eine Antwort, eine Entscheidung – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-nutzen-erheben-demo.streamlit.app/)** -->

Eine Risikotoleranz wird nicht gelesen, sondern aus der **Antwort auf eine Lotterie-Frage geschätzt**: „Lotterie 0 oder X GE mit je 1/2 gegen einen sicheren Betrag: bei welchem Betrag sind Sie indifferent?“
Die Wahl zwischen einem riskanten und einem sicheren Plan hängt dann an einer **Schwelle der Antwort**, nicht an der Risikotoleranz selbst. Die Demo misst im ausgedachten Kapazitätsfall, wie oft
Antwortrauschen, systematische Verzerrung und Rundung der Antwort diese Wahl ändern und was dagegen hilft (mehr Fragen, ein größerer Einsatz, genauere Antworten).

**Die Auszahlungen des Kapazitätsfalls sind ausgedacht; das Beispiel ist ein Modell, kein Fall. Rauschen, Verzerrung und Rundung der Antworten sind Annahmen des Modells, keine Messung an Menschen**
und keine gelesene Quelle: Die Größe echter Erhebungsfehler ist hier nicht gemessen.

## Einordnung

Die Demo gehört zum Bereich „Unter Unsicherheit entscheiden“. Sie setzt dort an, wo die Nachbar-Demos eine Risikotoleranz als **bekannte Zahl** annehmen:
[risiko-aequivalent-demo](https://github.com/sebastian-hanisch/risiko-aequivalent-demo) (Sicherheitsäquivalent und die Schwelle ρ*) und
[information-risikoaversion-demo](https://github.com/sebastian-hanisch/information-risikoaversion-demo) (Wert der Information in Abhängigkeit von ρ). Hier wird ρ unbekannt und aus einer Frage geschätzt;
weil die Wahl an einer Schwelle hängt, entscheidet das Rauschen der Antwort, nicht die Rechnung. Selbst eine fehlerfreie Erhebung rettet den Erwartungsnutzen nicht vor Wahlmustern wie dem von Allais:
das zeigt [erwartungsnutzen-grenze-demo](https://github.com/sebastian-hanisch/erwartungsnutzen-grenze-demo); hier ist die Erhebung die Annahme, dass die Person dem Erwartungsnutzen folgt.

Abgrenzung: [kuchen-vergroessern-demo](https://github.com/sebastian-hanisch/kuchen-vergroessern-demo) setzt die Risikotoleranz (γ = 1/ρ) als gegeben und nutzt das Sicherheitsäquivalent in einem Vertrag; hier wird ρ aus Antworten
geschätzt und die Wahl kippt. Das Erheben von **Gewichten** (Austauschraten ohne Risiko) gehört zur Karte „Gewichte erheben“ bei den Mehrkriterien-Demos; hier wird die **Nutzenfunktion** per Lotterie erfragt,
Maß ist das Kippen einer Wahl unter Unsicherheit. Die Erhebung von Skalierungskonstanten bei mehreren Attributen behandelt
[attribute-risiko-demo](https://github.com/sebastian-hanisch/attribute-risiko-demo); hier gibt es nur ein Attribut (Geld).

## Warum dieses Problem

Eine Entscheidungsanalyse braucht eine Nutzenfunktion; eine übliche Erhebung sind Lotterie-Fragen. Liegt die befragte Person nahe an der Schwelle, bei der zwei Pläne gleich gut sind, dann
kippt schon ein kleiner Fehler der Antwort die Empfehlung. Die Kernfragen der Demo: Wie kommt man von einer Antwort zu einer Risikotoleranz, und wann hängt die Wahl daran? Wie oft ändert Antwortrauschen die Wahl, und wie
genau muss die Antwort sein? Was hilft: mehr Fragen, ein größerer Einsatz, genauere Antworten?

## Modell

Exponentialnutzen auf dem Zuwachs x: u(x) = 1 − e^(−x/ρ) mit der **Risikotoleranz ρ in Geldeinheiten (GE)**; Sicherheitsäquivalent CE = −ρ ln E[e^(−x/ρ)] (die Nachbar-Demo kuchen-vergroessern-demo schreibt γ = 1/ρ je Euro).

- **Kapazitätsfall (ausgedacht, GE):** Plan G (groß bauen) zahlt +200 bei hoher und −100 bei niedriger Nachfrage, je Wahrscheinlichkeit 1/2; Plan K (klein bauen oder mieten) zahlt sicher +30. Der Erwartungswert von G (50) liegt über dem von K (30).
  G hat das größere Sicherheitsäquivalent genau dann, wenn ρ über der Schwelle **ρ\* = 555,8 GE** liegt (CE_G(ρ\*) = 30). Zum Vergleich: die Auszahlungsspanne von G ist 300 GE. Zweiter Fall: G zahlt +200 oder −50 (Erwartungswert 75), ρ\* = 158,05 GE.
- **Erhebungsfrage:** Lotterie 0 oder X (je 1/2). Wahre Antwort CE_wahr(ρ0) = −ρ0 ln((1 + e^(−X/ρ0))/2), wachsend in ρ0, höchstens X/2. Bei X = 100 ist die Schwelle der Antwort **CE\* = CE_wahr(ρ\*) = 47,75 GE**.
- **Fehlermodell (Annahme):** gemessene Antwort = wahre Antwort + Verzerrung b + Rauschen e, e ~ Normal(0, s²), je Frage unabhängig; bei m Fragen hat das Mittel die Streuung s/√m. Rundung auf Vielfache von h (.5 nach oben).
- **Entscheidung:** G genau dann, wenn die Antwort über CE\* liegt (bei Gleichstand K). Weil die Wahl in der Antwort monoton ist, vergleicht die Demo die Antwort mit der Schwelle; die geschätzte Risikotoleranz ρ̂ (Umkehrung von CE_wahr, ρ̂ unendlich ab Antwort ≥ X/2) dient der Anzeige.
  Ein Test prüft beide Wege gegeneinander.
- **Kippanteil** = Anteil der Erhebungsläufe, die anders wählen als die wahre Person: Φ(−|ΔCE|/(s/√m)) mit ΔCE = |CE_wahr(ρ0) − CE\*|. **Zwei Abstände nie verwechseln:** ΔCE (Abstand der Antwort zur Schwelle, bestimmt das Kippen) und
  |CE_G − CE_K| (Wertunterschied der beiden Pläne für die Person, bestimmt den Verlust beim Kippen).
- **Mehrverlust** = Kippanteil mal Wertunterschied, in GE: Verlust im Sicherheitsäquivalent der wahren Person gegen die für sie beste Wahl, also ex-post-Mehrkosten gegen ein Orakel; das ist nicht das Regret von Savage.
- Die Formeln stehen im 📐-Expander der App. EVPI steht nur als Zahlungsbereitschaft in GE, nie als Prozentwert.

## Methodik

Alle Rechnungen laufen live, es ist nichts vorgerechnet (Messung dieser README, nicht im Test: alle Experimente zusammen 0,3 bis 0,5 Sekunden je Eingabe, auch bei 40 000 Läufen, 1000 Fragen und gerundeten Einzelantworten; Python 3.14, Windows, eine CPU unter Last). Zufall nur aus einem ganzzahligen **SplitMix64** (`nue_rng.py`, Kopie aus der Nachbar-Demo plan-stoerung-demo, dort aus der geprüften Vorlage; Normalzahlen
über Box-Muller ohne `math.log` und `math.cos`, deshalb auf jeder Plattform dieselbe Folge; vektorisierte Fassung gleich der exakten Klasse bis 1e-13). Das Mittel von m Antworten wird als **eine** Normalzahl der Streuung s/√m gezogen (gleiche Verteilung);
nur das Runden **jeder** Antwort braucht m Ziehungen je Lauf, dann gilt Läufe × m ≤ 100 000. Der Zufalls-Seed steht in der Seitenleiste. Schwelle und Umkehrung sind Bisektionen (Standardbibliothek, numpy); ln((1 + e^(−z))/2) wird als `log1p(expm1(−z)/2)` gerechnet
(bei kleinem z = X/ρ löscht die naive Form Stellen aus).

Fünf Experimente: (1) **Ergebnis:** ein Erhebungslauf von Hand mit einstellbarem Antwortfehler, dazu das Handbeispiel in Brüchen; (2) **Wie oft kippt die Wahl?** Formel und Simulation, Verteilung von ρ̂; (3) **Wie genau muss die Antwort sein?**
höchstes Rauschen, Mehrverlust, eine Zeile zur Informationsbewertung; (4) **Welcher Einsatz?** Empfindlichkeit g, Kippen bei absolutem und bei mitwachsendem Rauschen; (5) **Falle:** Wiederholen, Verzerrung, Rundung.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten **im Kapazitätsfall (G = +200/−100, K = +30), mit Exponentialnutzen, Lotterie 0 oder X (X = 100, wenn nichts anderes steht), normalem additivem Rauschen und der Zähleinheit Erhebungslauf** (eine Person, m Fragen). „0,9 ρ\*“ steht für
ρ0 = 500,2 GE; das Preset „Person bei 0,9 ρ\*“ und das Handbeispiel benutzen ρ0 = 500 GE (0,8996 ρ\*). Formelwerte sind exakt reproduzierbar; **Messung dieser README** heißt: eigener Zufallsstrom, Zufalls-Seed und Läufe stehen daneben,
und der Test prüft ein Band. Die Zahlen sind eigene Rechnung dieser Demo, gerechnet mit `tools/nue_messungen.py`.

| Frage | Befund |
|---|---|
| Schwelle | ρ\* = 555,8 GE (Plan G gegen K), Schwelle der Antwort CE\* = 47,75 GE, Empfindlichkeit dCE/dρ = 0,00403 GE je GE bei X = 100. Zweiter Fall: ρ\* = 158,05 GE. Je größer der Erwartungswertvorsprung von G (20 gegen 45 GE) und je kleiner die Spanne von G (300 gegen 250 GE), desto kleiner ρ\*: 555,8 gegen 158,05 GE; der Vorsprung allein bestimmt ρ\* nicht. |
| Kippanteil (Formel, s = 2 GE, m = 1) | 13,3 % (0,5 ρ\*), 39,0 % (0,8), **45,1 %** (0,9), 45,9 % (1,1), 41,1 % (1,25), 28,7 % (2), 20,0 % (4); bei ρ0 = ρ\* genau 50 %. Person bei ρ0 = 500 GE (0,8996 ρ\*): 45,0 %. Mit m = 4 Fragen bei 0,9 ρ\*: nur 40,2 %. |
| Simulation im eigenen Strom (40 000 Läufe je Zelle, Zufalls-Seed 4711 bis 4717) | 13,5 / 38,8 / 45,2 / 46,2 / 41,5 / 28,8 / 19,9 % bei denselben Verhältnissen; alle sieben Zellen innerhalb von 4 Standardfehlern der Formel (größte Abweichung 1,4). |
| Rauschen für höchstens 5 % Kippen (m = 1) | s ≤ 1,355 / 0,340 / **0,151** / **0,124** / 0,273 / 0,682 / 1,024 GE bei 0,5 / 0,8 / 0,9 / 1,1 / 1,25 / 2 / 4 ρ\*. Bei ±10 % um ρ\* also 0,12 bis 0,15 GE, das sind 0,26 bis 0,32 % der Antwort an der Schwelle. |
| Fragen für höchstens 5 % (s = 2 GE, ohne Verzerrung) | m = 175 bei 0,9 ρ\*, m = 261 bei 1,1 ρ\* (nach m = ⌈(1,645 s/ΔCE)²⌉); für ρ0 = 500 GE: 174. |
| Mehrverlust (s = 2 GE, m = 1) | 2,47 / 1,89 / 0,97 / 0,82 / 1,62 / 2,85 / 2,99 GE bei 0,5 / 0,8 / 0,9 / 1,1 / 1,25 / 2 / 4 ρ\*, bei Wertunterschieden CE_G − CE_K (Betrag) von 18,7 / 4,8 / 2,2 / 1,8 / 3,9 / 9,9 / 14,9 GE: **nahe der Schwelle kippt die Wahl häufig und der einzelne Fehler ist billig, weit weg selten und teuer**; der erwartete Mehrverlust ist bei 0,5 ρ\* und 4 ρ\* mit 2,47 und 2,99 GE sogar größer als bei 0,9 ρ\* mit 0,97 GE (Spanne von G 300 GE). |
| Schätzung ρ̂ | Anteil ρ̂ = unendlich (Antwort ≥ 50 GE) bei ρ0 = ρ\*: 13,1 % (s = 2), 32,7 % (s = 5); 45,5 % bei 4 ρ\* und s = 5 (Formel Φ((CE0 − 50)/s); simuliert 12,95 / 32,5 / 45,5 %, 40 000 Läufe). Bei ρ0 = ρ\*, s = 2: Median ρ̂/ρ0 = 1,0, P10 = 0,465 (aus der Verteilung der Antwort gerechnet; die Simulation gibt 0,47), P90 unbegrenzt. SD(ρ̂) nach der Delta-Methode s/g = 496 GE (0,89 ρ\*), nur eine Größenordnung. |
| Einsatz X (absolutes Rauschen s = 2 GE, Person bei 0,9 / 1,1 ρ\*) | Kippen bei X = 100 / 200 / 400 / 800: 45,1 / 31,2 / 3,1 / 0,0 % (0,9 ρ\*) und 45,9 / 34,3 / 6,1 / 0,0 % (1,1 ρ\*). **Mit Rauschen proportional zum Einsatz (s·X/100):** 45,1 / 40,3 / 32,1 / 22,1 % und 45,9 / 42,0 / 35,0 / 25,5 %. Der Gewinn des großen Einsatzes ist bei absolutem Rauschen groß (45,1 auf 0,0 %) und bei mitwachsendem Rauschen kleiner (45,1 auf 22,1 %). g wächst von 0,00403 (X = 100) auf 0,20455 (X = 800), das Verhältnis ist 50,8; SD(ρ̂) = 496 gegen 9,8 GE. |
| Verzerrung (0,9 ρ\*, s = 2 GE) | Ohne Verzerrung: 45,1 / 40,2 / 30,9 / 10,7 / 0,0 % bei m = 1 / 4 / 16 / 100 / 1000. **Mit b = +0,5 GE: 55,0 / 59,9 / 69,2 / 89,5 %** bei m = 1 / 4 / 16 / 100. Die Verzerrungsgrenze, ab der die Wahl ohne jedes Rauschen kippt, ist ΔCE = 0,249 GE (0,52 % der Antwort) bei 0,9 ρ\* und 0,204 GE (0,42 %) bei 1,1 ρ\*. |
| Rundung der Antwort | Rundung auf h verschiebt die Schwelle um höchstens h/2 (bewiesen für die Regel, nicht als Aussage über Menschen): h = 0,5 / 1 / 2 / 5 / 10 GE um −0,004 / −0,254 / −0,754 / −0,254 / −2,754 GE. **Auf ganze GE gerundet, wählen ohne jedes Rauschen alle Personen von 499,2 bis 555,8 GE falsch** (0,898 bis 1 ρ\*; auch h = 5); h = 10: 248,3 bis 555,8 GE. Beispiel ρ0 = 520 GE (wahre Antwort 47,60): h = 0,5 → 47,5 → K (richtig), h = 1 → 48 → G (falsch), h = 5 → 50 → G (falsch). Auch die voreingestellte Person (ρ0 = 500 GE, wahre Antwort 47,50) wird mit h = 1 ohne Rauschen falsch gelesen (48 → G). Mit Rauschen (h = 10, 0,9 ρ\*, s = 2, m = 1): 89,5 % gegen 45,1 % ungerundet. Jede Antwort einzeln gerundet (Gitternäherung, h/m und plus h²/12 Varianz): 40,3 / 45,4 / 30,2 / 29,2 % in den Zellen (h, s, m) = (5, 2, 16), (5, 5, 16), (5, 5, 100), (1, 2, 16) (bei der ersten Zelle zeigt eine Simulation mit Rundung jeder Antwort 40,9 %, bei den anderen drei liegt sie höchstens 0,1 Prozentpunkte daneben); das Mittel zu runden behält die ganze Verschiebung (50,4 / 50,2 / 50,4 / 50,4 %). |
| Brücke zur Informationsbewertung (EVPI in GE, s = 2, m = 1, 60 000 Läufe, Zufalls-Seed 4801) | Bei ρ0 = ρ\* ist EVPI (Sicherheitsäquivalent) für die wahre Person 78,5 GE; an ρ̂ gerechnet liegt der Median bei 73,2, P10 bei 65,0 (ρ̂ unendlich gibt 65), P90 bei 77,6 GE; in 34 % der Läufe weicht der aus ρ̂ gerechnete EVPI-Wert um mehr als 10 % vom wahren Wert ab (ρ̂ selbst in 91 %), das Mittel liegt bei 72,3 GE. Bei ρ0 = 0,1 ρ\*: 31 bis 32 %. Mit erhobenem ρ̂ ist ein Satz über die Richtung, in die Risikoaversion den Wert der Information verschiebt, eine Aussage über eine Streuung. |
| Handbeispiel (Brüche) | Person mit r = e^(−25/ρ) = 1/2 (ρ = 36,07 GE): u(25) = 8/15, u(50) = 4/5, u(75) = 14/15; Sicherheitsäquivalent der Lotterie 0 oder 100: 22,81 GE (r^(CE/25) = 17/32). Antwortet sie beim Wahrscheinlichkeitsäquivalent p = 3/4 statt 4/5, widersprechen sich zwei Fragen um 26 %. |

### Zahl → Test

| Zahl | Test (in `tests/test_claims.py`) | Art |
|---|---|---|
| ρ\*, CE\*, g, zweiter Fall, EVPI 13,859 / 78,526 / 65 | `test_threshold_numbers` | Formel, Toleranz |
| Kippanteil-Tabelle, 50 %, m = 4, ρ0 = 500 GE | `test_flip_share_table_s2_m1` | Formel, Toleranz 0,05 Prozentpunkte |
| Rauschen und Fragen für 5 % | `test_noise_and_questions_for_at_most_five_percent` | Formel, exakte ganze Zahlen |
| Mehrverlust, Wertunterschiede | `test_value_gap_and_expected_loss` | Formel, Toleranz |
| Simulation im eigenen Strom | `test_simulation_in_the_own_stream_agrees_with_the_formula` | Band 4 Standardfehler und ±0,4 Punkte |
| Anteil ρ̂ unendlich, Median, P10, P90, SD(ρ̂) | `test_infinite_share_and_spread_of_the_estimate` | Formel und Simulationsband |
| Einsatztabelle | `test_stake_table` | Formel, Toleranz |
| Verzerrung, Verzerrungsgrenze | `test_bias_numbers`, `test_bias_growth_in_the_simulation` | Formel; Simulation als Band |
| Rundung: Verschiebung, Band, Beispiel ρ0 = 520 | `test_rounding_shift_and_band_numbers` | Formel, Toleranz |
| Rundung mit Rauschen, Gitternäherung | `test_rounding_with_noise_and_grid_approximation` | Formel, Toleranz 0,06 Punkte |
| EVPI an ρ̂ | `test_evpi_at_the_estimate` | Simulationsband |
| Handbeispiel | `test_hand_example_numbers_in_the_readme` | Brüche exakt, Prozentwerte mit Toleranz |

Nicht im Test, nur in dieser README: die Spanne von G (300 GE, Auszahlungsdifferenz 200 − (−100)) und das Verhältnis 50,8 (steht in `test_stake_table`).

## Befunde und Korrekturen gegenüber dem Plan

- **0,9 ρ\* gibt 45,1 %, nicht 45,0 %:** die Formel liefert 45,05 % (frühere Messung: 0,4505); die Rundung auf eine Stelle ergibt 45,1 %. Die Person ρ0 = 500 GE (0,8996 ρ\*) liegt bei 45,0 %. Die App meldet den Wert der gewählten Person.
- **89,5 statt 89,6 %** (Verzerrung +0,5 GE, m = 100, 0,9 ρ\*): die frühere Messung zeigte vier Stellen (0,8955); mit voller Genauigkeit sind es 89,547 %, also 89,5 %.
- **Mehrverlust aus der Formel:** 2,47 / 1,89 / 0,97 / 0,82 / 1,62 / 2,85 / 2,99 GE statt der früher simulierten 2,49 / 1,90 / 0,97 / 0,83 / 1,62 / 2,86 / 2,98 GE; die Unterschiede liegen im Simulationsrauschen der früheren Zahl.
- **Band der Falschwähler bei h = 25:** rechnerisch beginnt es bei 95,8 GE (aus der Schwelle berechnet, ohne Raster); die frühere Aufzählung nannte 111,2 GE, weil ihr Raster erst bei 0,2 ρ\* (111,2 GE) begann. Bei h ≤ 10 stimmen beide überein.
- **Fragen für 5 %:** 175 (0,9 ρ\*) und 261 (1,1 ρ\*); für die Person ρ0 = 500 GE des Presets 174.
- **Keine vorgerechnete Messreihe:** der vektorisierte Zufallsstrom (SplitMix64, Reihen für Logarithmus und Kosinus) rechnet 100 000 Normalzahlen in etwa 15 Millisekunden; die frühere Messung veranschlagte rund 68 Mikrosekunden je Normalzahl und Vorrechnen. Alles ist live.
- **Großer Einsatz bei relativem Rauschen:** der frühere Plantext sagte, bei mitwachsendem Rauschen „bleibe der Gewinn aus“; gemessen sinkt der Kippanteil von 45,1 auf 22,1 % (X = 800, 0,9 ρ\*), der Gewinn ist kleiner, nicht null. Die App und diese README sagen es so.
- **Absolutes und relatives Rauschen:** „relativ“ heißt hier s·X/100 GE (bei X = 100 gleich dem eingestellten s); die frühere Messung nannte „2 % von X“ für s = 2.
- **Experiment 4 (Einsatz)** bleibt ein eigener Abschnitt; die Seite wurde nicht gekürzt. Experiment 1 hat keine zweite Frageart als Regler: das Wahrscheinlichkeitsäquivalent steht nur im Handbeispiel in Brüchen.
- **Gitternäherung:** die Zahlen gelten als Näherung, nicht als Beweis; die größte Abweichung zur Simulation liegt in den vier gemessenen Zellen bei 0,012 (Test: gleiche Toleranz, 4 000 bis 25 000 Läufe je Zelle).

## Ehrliche Grenzen

- **Das Fehlermodell ist eigene Annahme.** Ob echte Antworten normal, additiv und je Frage unabhängig sind, ist weder gemessen noch gelesen. Wiederholte Fragen derselben Person sind in der Wirklichkeit korreliert; die Formel mit s/√m gilt nur für unabhängige Fragen.
- **Größe der Verzerrung und des Verfahrensunterschieds sind hier nicht gemessen.** Dass Erhebungsergebnisse vom Verfahren abhängen, berichten Bleichrodt, Pinto und Wakker (*Management Science* 47(11), 2001,
  [Fassung beim Autor](https://personal.eur.nl/bleichrodt/ms2001.pdf); gelesen: Zusammenfassung, Einleitung, die Abschnitte zur Abweichung der Verfahren, Ergebnisse und Schluss): Nach Hershey und Schoemaker (1985, hier nur
  nach Bleichrodt u. a. zitiert) und weiteren Studien zeigen die meisten Befragten bei der Wahrscheinlichkeitsfrage mehr Risikoscheu als bei der Frage nach dem Sicherheitsäquivalent. Die Autoren erklären das mit
  Wahrscheinlichkeitsgewichtung und Verlustaversion; die Sicherheitsäquivalent-Frage ist danach durch die Gewichtung verzerrt, nicht durch die Verlustaversion. Sie schlagen Korrekturformeln vor, mit denen in ihrem Experiment
  (Lebensdauern, nicht Geld) die Abweichungen zwischen diesen beiden Fragen verschwinden. Die Demo übernimmt daraus keine Zahl. Die Richtung b > 0 steht für ein Verfahren mit risikofreudigeren Antworten, die Größe ist ein
  Regler; dass die Antwort bei b = 0 unverzerrt ist, ist eine Annahme dieser Demo.
- **Ein Fall, ein Verhältnis der Lotterie (1/2), Exponentialnutzen.** Für den zweiten Fall gibt es nur ρ\* und die Live-Rechnung, keine eigene Messtabelle. Potenznutzen (vermögensabhängig) ist nicht gemessen.
- **Der große Einsatz** gewinnt viel nur mit der Annahme, dass das Rauschen nicht mitwächst, und setzt voraus, dass jemand bei X = 800 GE dieselbe Risikotoleranz zeigt wie bei X = 100 GE. Echte Rahmung, Antwortrundung und Sicherheitseffekt sind nicht modelliert.
- **Die Delta-Methode** für SD(ρ̂) ist bei X = 100 nur eine Größenordnung: 13 % der Antworten liegen über X/2 und verletzen die Voraussetzung kleiner Streuung.
- **ρ\* ist nur gegen eine sichere Alternative eine einzelne Zahl;** zwischen zwei riskanten Plänen kann es zwei Kipppunkte geben.
- **Rundung** ist als Rundung auf Vielfache von h (.5 nach oben) modelliert; andere Regeln und je Antwort gerundete, korrelierte Fehler sind nicht gemessen. „Rundung verschiebt höchstens um h/2“ ist eine bewiesene Aussage über die Regel, nicht über Menschen.
- **EVPI an ρ̂** ist nur im Kapazitätsfall gemessen und nur für s = 2 GE, m = 1, X = 100.
- Gemessen unter Windows (Python 3.14, numpy, SciPy); die Linux-Prüfung der Suite steht am Ende der Verifikation.

## Verifikation

Testzahl: **131 Tests** (`pytest tests/ -v`).

- **Kern:** Sicherheitsäquivalent, Umkehrung, Schwelle, Empfindlichkeit, Rundung gegen Handrechnung (Brüche, Taschenrechnerwerte) in `tests/test_utility.py`.
- **Orakel** (`tests/test_oracle_nutzen_erheben.py`, anderer Rechenweg): Sicherheitsäquivalent gegen numerischen Nutzen mit `brentq`, `decimal` (50 Stellen) und die γ-Formel; Umkehrung gegen `brentq`; Entscheidung über die Schwelle gleich Entscheidung über ρ̂;
  ρ\* gegen Raster, Bisektion in `decimal` und `brentq`; Kippanteil gegen Quadratur (`scipy.integrate.quad`, 1e-10), Aufzählung (Mittelpunktregel, 1e-4), diskretes Binomial-Rauschen in exakten Brüchen (0,01) und Simulation im eigenen Strom (4 Standardfehler);
  g gegen zentrale Differenz und Grenzwert ln 2; Rundung gegen Aufzählung über 24 001 Personen und Beweis der Verschiebungsregel in Brüchen; Gitternäherung gegen Simulation; EVPI gegen Handformel.
- **Eigenschaftstests** (`tests/test_eigenschaften_nutzen_erheben.py`): Skalieren aller GE-Beträge ändert den Kippanteil nicht; Kippen(s, m) = Kippen(s/√m, 1); bei ρ0 = ρ\* genau 1/2; Kippen fällt mit dem Abstand und steigt mit s; für Verzerrung über der Grenze wächst das Kippen mit m
  (2000 Zufallsfälle), darunter fällt es; Spiegelung von b; gleicher Zufalls-Seed gibt gleiche Ausgabe, die ersten Läufe hängen nicht von der Zahl der Läufe ab.
- **Randfälle** (`tests/test_edge_cases.py`): s = 0, Gleichstand an der Schwelle, ρ sehr groß und sehr klein, Antwort ≤ 0 und ≥ X/2, h > X/2, h = 0, Läufe × Fragen an der Obergrenze.
- **Claims** (`tests/test_claims.py`): jede Zahl der README, Tabelle „Zahl → Test“ oben. **Verdikte** (`tests/test_verdicts.py`) als reine Funktionen an handgesetzten Werten, je Preset die erwartete Verdikt-Zeile (`tests/test_presets.py`).
- **Zufallsstrom** (`tests/test_rng.py`): Referenzfolge von SplitMix64, Feld gleich Klasse, Normalzahlen gleich der exakten Fassung.
- **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an beiden Rändern, jede Option an beiden Enden, höchste Rechenlast), Footer, Layout (Schnellstart in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben; jede Regleränderung hebt es auf), Laufzeit-Importe.
- **Linux-Prüfung:** `tools/demo_linux_check.py` (Docker): grün (Docker, Python 3.12, 131 Tests in 68 s)

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Kopf, Ergebnis, Kernfragen, vier Experimente, Grenzen, 📐-Expander |
| `nue_utility.py` | Kern: Exponentialnutzen, Sicherheitsäquivalent, Umkehrung ρ̂, Empfindlichkeit, Handbeispiel in Brüchen |
| `nue_scenario.py` | Kapazitätsfall und zweiter Fall, Schwelle ρ\*, Wertunterschied, EVPI |
| `nue_elicit.py` | Fehlermodell (Rauschen, Verzerrung, Rundung), Kippanteil als Formel und Simulation, Tabellen |
| `nue_evaluation.py` | Einstellungen, Kennzahlen je Experiment, Verdikte als reine Funktionen |
| `nue_rng.py` | SplitMix64, Normalzahlen ohne C-Bibliothek |
| `nue_constants.py` | Regler-Grenzen, Farben, Presets |
| `nue_layout.py` | Fester Kopf (Stylesheet) |
| `nue_presets.py` | Permalink (Begrenzen, Einrasten), Presets, Zufalls-Seed-Button |
| `nue_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tools/nue_messungen.py` | druckt die Zahlen dieser README |
| `requirements-dev.txt` | Laufzeit plus pytest und SciPy (nur für die Gegenproben) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Kern, Orakel, Eigenschaften, Randfälle, Claims, Verdikte, Presets, Zufallsstrom, AppTest-Smoke-Test, Layout, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

- **Wahrscheinlichkeitsäquivalent mit Rauschen** und ein Vergleich der Verfahren: Die Demo übernimmt aus der Literatur keine Größe des Unterschieds; das Handbeispiel zeigt nur die Brüche.
- **Mehrere Lotterien mit Anpassung** (Regression von ρ über mehrere Einsätze) und korrelierte Wiederholungen derselben Person als Regler.
- **Potenznutzen** (vermögensabhängig) und weitere Fälle neben den zwei gerechneten.
- **PDF-Export** der Ergebnisse.
- **Mehrere Attribute** und die Erhebung von Gewichten: siehe die Verweise in der Einordnung.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und pandas.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html).
