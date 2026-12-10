# Mochi 🐾

Een bureaublad-poes die op je taakbalk woont.

[![Filmpje van alles wat Mochi doet](docs/mochi.webp)](docs/mochi.mp4)

*Klik op het filmpje voor de scherpe versie.*

## Starten

```powershell
.\.venv\Scripts\pythonw.exe mochi.pyw
```

Bij de eerste start zet Mochi zichzelf in de Windows-opstart (HKCU\…\Run). Uitzetten kan via het tray-icoon → *Starten met Windows*.

## Wat ze doet

- zit, likt zich, ligt en valt in slaap (vooral als je een tijdje niks doet)
- loopt en rent rond, krijgt soms de zoomies
- jaagt op je muis, ook op een ander scherm, en springt ernaar tot zo'n 600 pixels hoog
- kijkt naar je muis
- **steelt je muis**: rent eronder, grijpt de cursor en sleept hem mee. Klik om hem terug te pakken
- **steelt je venster**: sleept het actieve venster bijna van het scherm. Tray → *Geef gestolen vensters terug*

## Interactie

- **muis heen en weer over haar heen bewegen**: aaien. Ze geniet, spint en smelt weg als je doorgaat
- **klikken**: kort kopje geven
- **slepen**: optillen; loslaten = ze valt terug naar de taakbalk
- **rechtsklik / tray-icoon**: menu met ondeugendheid (Braaf / Normaal / Chaos), grootte, acties en afsluiten
- **linksklik op tray-icoon**: roept Mochi naar je muis

## Sprites opnieuw uitsnijden

Vervang `assets/spritesheet_v3.jpg` (8 kolommen × 9 rijen op groen: lopen, rennen, zitten, liggen, spelen, likken, bijten, aaien, springen) en draai:

```powershell
.\.venv\Scripts\python.exe tools\build_sprites.py
```
