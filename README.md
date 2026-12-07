# Intake Temperature Estimator

Ett Python-skript i PyTorch (`main.py`) som tränar ett neuralt nätverk på att uppskatta insugstemperatur utifrån syre, avgaser och bränslemängd.

## Hur koden kom till och hur den fungerar

Vi hade ingen mätdata från en riktig motor, så vi började med att generera 500 rader "fake" data för tre signaler: `oxygen` (0 till 20), `exhaust_gas` (0 till 100) och `fuel` (0 till 10). För att ge modellen något att träna på, skripten räknar då ut måltemperaturen `y` enligt:

```python
y = 20 + (exhaust_gas * 0.5) + (fuel * 2.0) - (oxygen * 0.3)
```

Mer avgaser och bränsle ger alltså varmare temperatur och mer syre sänker den lite. Modellen får bara se indatan `X` och måltemperaturen `y`, inte själva formeln.

### Modell och val under vägen

- **Nätverksstruktur:** Modellen är byggd med `nn.Sequential` och har 3 inputs, ett dolt lager med 16 noder, `ReLU` och 1 output. Vi lade in `ReLU` mellan lagren eftersom två `Linear`-lager direkt efter varandra annars bara kollapsar till en vanlig linjär ekvation, vilket begränsar modellen om man senare byter ut datan mot mer olinjära motormätningar.
- **Adam som optimerare:** De tre insignalerna ligger i rätt olika storleksordning (`exhaust_gas` går upp till 100 medan `fuel` stannar vid 10). När man kör vanlig `SGD` med learning rate `0.01` direkt på oskalad data i den storleken sticker gradienterna iväg direkt och ger `NaN` om man inte normaliserar indatan först. Med `torch.optim.Adam` fungerade träningen stabilt direkt på råvärdena, eftersom `Adam` skalar om steglängden per vikt automatiskt.
- **Träningslängd:** Vid 100 epoker låg felet fortfarande kvar runt 30, vilket gav några graders avvikelse i slutet. Med 500 epoker och `lr=0.01` hinner vikterna ställa in sig så att felet kommer ner under 1.

## Resultat vid körning

När man kör `python3 main.py` ser utskriften ut ungefär så här (siffrorna varierar lite mellan körningar eftersom datan och startvikterna slumpas):

```text
Epoch 0 - Fel (loss): 1989.83
Epoch 100 - Fel (loss): 31.96
Epoch 200 - Fel (loss): 14.72
Epoch 300 - Fel (loss): 3.87
Epoch 400 - Fel (loss): 0.38
Modellen gissar att tempen är: 51.84 grader
```

### Vad siffrorna betyder

- **Fel (loss):** Skriptet mäter felet med `MSELoss`, som tar medelvärdet av `(gissning - rätt svar)^2`. Vid `Epoch 0` är vikterna helt slumpmässiga och felet är stort (`1989.83`). För varje hundrade epok har `loss.backward()` och `optimizer.step()` justerat vikterna så att felet krymper ner till `0.38` vid `Epoch 400` (vilket motsvarar ett snittfel på ungefär 0.6 grader, eftersom roten ur `0.38` är ca `0.62`).
- **Testvärdet på slutet:** Efter träningen testas modellen med värdena `oxygen=10`, `exhaust_gas=50` och `fuel=5`. Sätter man in dem i formeln för hand (`20 + 25 + 10 - 3`) blir rätt temperatur `52.0` grader. Modellen landar på `51.84` grader, alltså knappt två tiondels grad ifrån rätt svar på en kombination den inte tränats specifikt på.

## Köra skriptet

Installera PyTorch och kör `main.py`:

```bash
pip install torch
python3 main.py
```
