from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QDir, QLockFile
from PySide6.QtGui import QAction, QActionGroup, QIcon
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import winapi
from .cat import Mochi
from .settings import Settings

ENTRY = Path(__file__).resolve().parent.parent / "mochi.pyw"


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    lock = QLockFile(QDir.tempPath() + "/mochi-widget.lock")
    if not lock.tryLock(100):
        return 0  # Mochi is already running

    settings = Settings.load()
    if settings.first_run:
        winapi.set_autostart(True, str(ENTRY))
        settings.first_run = False
        settings.save()

    cat = Mochi(settings)
    cat.show()

    menu = QMenu()
    menu.addAction("Roep Mochi hierheen", cat.come_here)
    acts = menu.addMenu("Laat Mochi…")
    acts.addAction("je muis stelen", lambda: cat.do_now("mouse"))
    acts.addAction("je venster stelen", lambda: cat.do_now("window"))
    acts.addAction("naar je muis kijken", lambda: cat.do_now("watch"))
    acts.addAction("met de muis spelen", lambda: cat.do_now("play"))
    acts.addAction("rondrennen", lambda: cat.do_now("zoomies"))
    acts.addAction("zich wassen", lambda: cat.do_now("lick"))
    acts.addAction("springen", lambda: cat.do_now("jump"))
    acts.addAction("slapen", lambda: cat.do_now("sleep"))
    menu.addAction("Geef gestolen vensters terug", cat.give_back_windows)
    menu.addSeparator()

    naughty = menu.addMenu("Ondeugendheid")
    group = QActionGroup(naughty)
    for lvl, label in enumerate(["Braaf", "Normaal", "Chaos"]):
        a = QAction(label, naughty, checkable=True, checked=settings.naughtiness == lvl)
        a.triggered.connect(lambda _=False, lvl=lvl: (setattr(settings, "naughtiness", lvl), settings.save()))
        group.addAction(a)
        naughty.addAction(a)
    naughty.addSeparator()

    def toggle(attr):
        def f(checked):
            setattr(settings, attr, checked)
            settings.save()
        return f

    a = QAction("Mag de muis stelen", naughty, checkable=True, checked=settings.steal_mouse)
    a.toggled.connect(toggle("steal_mouse"))
    naughty.addAction(a)
    a = QAction("Mag vensters stelen", naughty, checkable=True, checked=settings.steal_windows)
    a.toggled.connect(toggle("steal_windows"))
    naughty.addAction(a)

    size = menu.addMenu("Grootte")
    sgroup = QActionGroup(size)
    for label, s in [("Klein", 0.7), ("Normaal", 1.0), ("Groot", 1.35)]:
        a = QAction(label, size, checkable=True, checked=abs(settings.scale - s) < 0.01)

        def set_scale(_=False, s=s):
            settings.scale = s
            settings.save()
            cat.apply_scale()

        a.triggered.connect(set_scale)
        sgroup.addAction(a)
        size.addAction(a)

    auto = QAction("Starten met Windows", menu, checkable=True, checked=winapi.autostart_enabled())
    auto.toggled.connect(lambda on: winapi.set_autostart(on, str(ENTRY)))
    menu.addAction(auto)
    menu.addSeparator()

    def quit_app():
        cat.give_back_windows()
        app.quit()

    menu.addAction("Afsluiten", quit_app)
    cat.tray_menu = menu

    tray = QSystemTrayIcon(QIcon(cat.icon_pixmap()), app)
    tray.setToolTip("Mochi 🐾")
    tray.setContextMenu(menu)
    tray.activated.connect(lambda reason: cat.come_here() if reason == QSystemTrayIcon.Trigger else None)
    tray.show()

    return app.exec()
