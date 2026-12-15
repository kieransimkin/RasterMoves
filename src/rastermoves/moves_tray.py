"""Optional Windows/macOS/Linux tray companion for the RasterMoves bitmap stream."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
import sqlite3
from pathlib import Path
import sys

from . import __version__
from .moves_receiver import Frame, History, Receiver, history_directory
from .moves_composite import Tree, compose, group_key


def describe(frame: Frame) -> str:
    m = frame.metadata
    stage = m["stage"].capitalize()
    if "tile_index" in m and "tile_count" in m:
        stage += f" {m['tile_index']}/{m['tile_count']}"
    title = m.get("workflow", {}).get("title")
    return (f"{title} · " if title else "") + f"{stage} · {m['width']} × {m['height']} · PID {m['pid']}"


def details(frame: Frame) -> str:
    m = frame.metadata
    when = datetime.fromtimestamp(frame.received_ns / 1e9).strftime("%d %b %Y %H:%M:%S")
    operation = m.get("phase", m["operation"])
    model = m.get("model_id", "")
    x, y, w, h = m["rect"]
    cw, ch = m["canvas"]
    return (f"{when} · #{m['sequence']} · {operation}" + (f" · {model}" if model else "") +
            f"\nPosition: {x}, {y} · {w} × {h} on {cw} × {ch}" +
            (f" · attempt {m['attempt']}" if "attempt" in m else ""))


# Keep PySide6 out of CLI/model imports and allow --help without the tray extra.
def run_gui(args, owner=None):
    from PySide6.QtCore import Qt, QSize, QTimer, QSettings, QLockFile, QUrl
    from PySide6.QtGui import QAction, QIcon, QPixmap, QImage, QImageReader, QDesktopServices, QPainter, QColor
    from PySide6.QtWidgets import (QApplication, QSystemTrayIcon, QWidget, QVBoxLayout, QHBoxLayout,
                                  QLabel, QPushButton, QListWidget, QListWidgetItem, QMenu, QCheckBox,
                                  QSplitter, QMessageBox, QAbstractItemView, QSizePolicy, QComboBox)

    def text_label(text=""):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        return label

    def read_preview(path: Path, bounds: QSize):
        reader = QImageReader(str(path), b"png")
        size = reader.size()
        if size.isValid() and (size.width() > bounds.width() or size.height() > bounds.height()):
            reader.setScaledSize(size.scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio))
        return reader.read()

    class PreviewLoader:
        """One decode worker; at most one pending preview per UI surface."""
        def __init__(self):
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moves-preview")
            self.pending = {}
            self.generation = {}
            self.active = None
            self.timer = QTimer()
            self.timer.timeout.connect(self.poll)
            self.timer.start(50)

        def request(self, key, path, bounds, callback, *, renderer=read_preview):
            generation = self.generation.get(key, 0) + 1
            self.generation[key] = generation
            self.pending[key] = (generation, path, QSize(bounds), callback, renderer)
            self.poll()

        def cancel(self, key):
            self.generation[key] = self.generation.get(key, 0) + 1
            self.pending.pop(key, None)

        def busy(self, key):
            return key in self.pending or (self.active is not None and self.active[0] == key
                                           and self.active[1] == self.generation.get(key))

        def poll(self):
            if self.active is not None:
                key, generation, callback, future = self.active
                if not future.done():
                    return
                self.active = None
                if self.generation.get(key) == generation:
                    try:
                        image = future.result()
                        pix = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
                    except Exception:
                        pix = QPixmap()
                    callback(pix)
            if self.pending:
                # A popup should not wait behind repeated history-window resizes.
                key = "popup" if "popup" in self.pending else next(iter(self.pending))
                generation, path, bounds, callback, renderer = self.pending.pop(key)
                self.active = (key, generation, callback, self.executor.submit(renderer, path, bounds))

        def close(self):
            self.timer.stop()
            self.pending.clear()
            self.executor.shutdown(wait=False, cancel_futures=True)

    def tray_icon():
        # Generated vector-like raster icon; independent of model assets and themes.
        pix = QPixmap(64, 64)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#236c87"))
        painter.drawRoundedRect(3, 3, 58, 58, 12, 12)
        for x, y, col in [(12, 12, "#d5f2fa"), (34, 12, "#6ecce7"),
                          (12, 34, "#6ecce7"), (34, 34, "#ffffff")]:
            painter.setBrush(QColor(col))
            painter.drawRoundedRect(x, y, 18, 18, 3, 3)
        painter.end()
        return QIcon(pix)

    class Popup(QWidget):
        def __init__(self, owner):
            super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                             Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
            self.owner = owner
            self.frame_id = None
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setObjectName("movesPopup")
            self.setStyleSheet("""
                QWidget#movesPopup { background: #182431; border: 1px solid #53687d; border-radius: 12px; }
                QLabel { color: #f2f6fc; background: transparent; }
                QPushButton { color: #f2f6fc; background: #30455a; border: 0; padding: 7px; border-radius: 6px; }
                QPushButton:hover { background: #42627e; }
            """)
            self.setFixedWidth(346)
            layout = QVBoxLayout(self)
            layout.setContentsMargins(13, 12, 13, 12)
            top = QHBoxLayout()
            name = text_label("RASTERMOVES  ·  LIVE BITMAP")
            name.setStyleSheet("font-weight: bold; color: #9fd9ee; font-size: 11px;")
            top.addWidget(name, 1)
            close = QPushButton("×")
            close.setFixedWidth(28)
            close.clicked.connect(self.dismiss)
            top.addWidget(close)
            layout.addLayout(top)
            self.preview = QLabel()
            self.preview.setFixedSize(318, 180)
            self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.preview.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(self.preview)
            self.title = text_label()
            self.title.setStyleSheet("font-weight: bold; font-size: 14px;")
            layout.addWidget(self.title)
            self.info = text_label()
            self.info.setStyleSheet("color: #bccddd; font-size: 11px;")
            layout.addWidget(self.info)
            bottom = QHBoxLayout()
            view = QPushButton("View workflow")
            view.clicked.connect(self.open_current)
            bottom.addWidget(view, 1)
            pause = QPushButton("Pause popups")
            pause.clicked.connect(lambda: owner.set_mode("paused"))
            bottom.addWidget(pause, 1)
            layout.addLayout(bottom)
            self.timer = QTimer(self)
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.hide)

        def show_frame(self, frame, backlog=0):
            def assembled(_path, bounds):
                # Rebuild from the archive, not the coalesced popup queue.
                # An authoritative final for this pass automatically wins.
                from io import BytesIO
                tree = Tree()
                key = group_key(frame)
                for candidate in self.owner.history.related_frames(frame):
                    if group_key(candidate) == key:
                        tree.add(candidate)
                node = tree.nodes.get(key[0])
                canvas = node.groups.get(key) if node else None
                if canvas is None:
                    return read_preview(frame.path, bounds)
                data = BytesIO()
                compose(canvas, (bounds.width(), bounds.height())).save(data, "PNG")
                return QImage.fromData(data.getvalue(), "PNG")

            self.owner.loader.request("popup", frame.path, self.preview.size(),
                                      lambda pix: self.present(frame, backlog, pix),
                                      renderer=assembled if (frame.metadata["stage"] == "tile" or
                                          frame.metadata.get("workflow_role") in {"output", "cached"}) else read_preview)

        def present(self, frame, backlog, pix):
            self.frame_id = frame.id
            if pix.isNull():
                self.preview.setText("Preview unavailable — original saved")
            else:
                self.preview.setPixmap(pix)
            self.title.setText(describe(frame))
            suffix = f" · {backlog} more archived" if backlog else ""
            self.info.setText(f"#{frame.metadata['sequence']} · {frame.metadata.get('phase', frame.metadata['operation'])}" + suffix)
            self.adjustSize()
            # Tray coordinates on Windows, macOS menu bar and compatible Linux DEs;
            # some Wayland compositors do not allow application-controlled position.
            tray_rect = self.owner.tray.geometry()
            screen = QApplication.screenAt(tray_rect.center()) if tray_rect.isValid() else None
            screen = screen or QApplication.primaryScreen()
            if screen is not None:
                area = screen.availableGeometry()
                x = area.right() - self.width() - 12
                y = area.bottom() - self.height() - 12
                if tray_rect.isValid() and tray_rect.center().y() < area.center().y():
                    y = area.top() + 12
                self.move(max(area.left(), x), max(area.top(), y))
            self.show()
            self.raise_()
            self.timer.start(5000)

        def dismiss(self):
            self.owner.loader.cancel("popup")
            self.timer.stop()
            self.hide()

        def open_current(self):
            self.dismiss()
            if self.frame_id is not None:
                self.owner.show_workflow(self.owner.history.get(self.frame_id))

    class ArchiveWindow(QWidget):
        PAGE_SIZE = 100

        def __init__(self, owner):
            super().__init__()
            self.owner = owner
            self.selected = None
            self.oldest = None
            self.setWindowTitle("RasterMoves · Live bitmap history")
            self.resize(960, 640)
            layout = QVBoxLayout(self)
            self.status = text_label("Searching for RasterMoves instances…")
            layout.addWidget(self.status)
            controls = QHBoxLayout()
            self.finals = QCheckBox("Final images only")
            self.finals.toggled.connect(lambda _: self.refresh())
            controls.addWidget(self.finals)
            self.follow = QCheckBox("Follow latest")
            self.follow.setChecked(True)
            controls.addWidget(self.follow)
            self.popup_mode = QComboBox()
            for mode, label in (("all", "All popups"), ("final", "Final popups"), ("paused", "Popups paused")):
                self.popup_mode.addItem(label, mode)
            self.popup_mode.setCurrentIndex(self.popup_mode.findData(owner.mode))
            self.popup_mode.currentIndexChanged.connect(lambda _: owner.set_mode(self.popup_mode.currentData()))
            controls.addWidget(self.popup_mode)
            controls.addStretch(1)
            latest = QPushButton("Latest")
            latest.clicked.connect(lambda: self.refresh())
            controls.addWidget(latest)
            folder = QPushButton("Open archive folder")
            folder.clicked.connect(lambda: owner.open_path(owner.history.images))
            controls.addWidget(folder)
            quit_button = QPushButton("Quit tray")
            quit_button.clicked.connect(owner.app.quit)
            controls.addWidget(quit_button)
            layout.addLayout(controls)
            splitter = QSplitter(Qt.Orientation.Horizontal)
            left = QWidget()
            left_layout = QVBoxLayout(left)
            left_layout.setContentsMargins(0, 0, 0, 0)
            self.list = QListWidget()
            self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.list.currentItemChanged.connect(self.select_item)
            left_layout.addWidget(self.list, 1)
            self.older = QPushButton("Load older images")
            self.older.clicked.connect(self.load_older)
            left_layout.addWidget(self.older)
            splitter.addWidget(left)
            right = QWidget()
            right_layout = QVBoxLayout(right)
            self.preview = QLabel("Select an image to preview it")
            self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.preview.setMinimumSize(320, 240)
            self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.preview.setTextFormat(Qt.TextFormat.PlainText)
            self.preview.setStyleSheet("background: #202832; color: #e9eef3;")
            right_layout.addWidget(self.preview, 1)
            self.info = text_label()
            right_layout.addWidget(self.info)
            actions = QHBoxLayout()
            self.original = QPushButton("Open original PNG")
            self.original.clicked.connect(lambda: owner.open_path(self.selected.path) if self.selected else None)
            self.original.setEnabled(False)
            actions.addWidget(self.original)
            reveal = QPushButton("Open image folder")
            reveal.clicked.connect(lambda: owner.open_path(self.selected.path.parent) if self.selected else None)
            actions.addWidget(reveal)
            right_layout.addLayout(actions)
            splitter.addWidget(right)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 2)
            layout.addWidget(splitter, 1)

        def closeEvent(self, event):
            if QSystemTrayIcon.isSystemTrayAvailable():
                event.ignore()
                self.hide()
            else:
                self.owner.app.quit()
                event.accept()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            # Avoid re-decoding the same large PNG on every pixel of window drag.
            if self.selected is not None and hasattr(self.owner, "resize_timer"):
                self.owner.resize_timer.start(180)

        def render_preview(self):
            if self.selected is None:
                return
            size = self.preview.size().boundedTo(QSize(1600, 1000))
            self.owner.loader.request("history", self.selected.path, size, self.present_preview)

        def present_preview(self, pix):
            if pix.isNull():
                self.preview.setText("Cannot decode preview. The original PNG remains archived.")
            else:
                self.preview.setPixmap(pix)

        def select_item(self, current, _previous):
            if current is None:
                return
            self.display(self.owner.history.get(current.data(Qt.ItemDataRole.UserRole)))

        def display(self, frame):
            if frame is None:
                return
            self.selected = frame
            self.preview.setText("Loading preview…")
            self.info.setText(describe(frame) + "\n" + details(frame))
            self.original.setEnabled(True)
            self.render_preview()

        def append_frames(self, frames):
            for frame in frames:
                timestamp = datetime.fromtimestamp(frame.received_ns / 1e9).strftime("%H:%M:%S")
                item = QListWidgetItem(f"{timestamp}  #{frame.metadata['sequence']}\n{describe(frame)}")
                item.setData(Qt.ItemDataRole.UserRole, frame.id)
                self.list.addItem(item)
            if frames:
                self.oldest = frames[-1].id
            self.older.setEnabled(len(frames) == self.PAGE_SIZE)

        def refresh(self, frame_id=None):
            previous = self.selected.id if self.selected and not self.follow.isChecked() else None
            self.list.blockSignals(True)
            self.list.clear()
            self.oldest = None
            self.append_frames(self.owner.history.recent(limit=self.PAGE_SIZE, final_only=self.finals.isChecked()))
            wanted = frame_id if frame_id is not None else previous
            row = next((i for i in range(self.list.count())
                        if self.list.item(i).data(Qt.ItemDataRole.UserRole) == wanted), -1)
            if row < 0 and frame_id is not None:
                # A notification may refer to a row older than the current page.
                frame = self.owner.history.get(frame_id)
                if frame is not None:
                    item = QListWidgetItem(describe(frame))
                    item.setData(Qt.ItemDataRole.UserRole, frame.id)
                    self.list.insertItem(0, item)
                    row = 0
            if row < 0 and self.list.count():
                row = 0
            self.list.setCurrentRow(row)
            self.list.blockSignals(False)
            if row >= 0:
                self.select_item(self.list.item(row), None)
            else:
                self.selected = None
                self.owner.loader.cancel("history")
                self.preview.setText("No received bitmaps yet")
                self.info.clear()
                self.original.setEnabled(False)

        def load_older(self):
            if self.oldest is not None:
                self.follow.setChecked(False)
                self.append_frames(self.owner.history.recent(before=self.oldest, limit=self.PAGE_SIZE,
                                                             final_only=self.finals.isChecked()))

    class Controller:
        def __init__(self, app, history):
            self.app, self.history = app, history
            self.settings = QSettings("RasterMoves", "BitmapTray")
            self.mode = self.settings.value("popupMode", "all", type=str)
            if self.mode not in {"all", "final", "paused"}:
                self.mode = "all"
            if args.no_popups:
                self.mode = "paused"
            self.pending = deque(maxlen=20)
            self.skipped = 0
            self.cursor = history.latest_id()  # no notification replay at startup
            self.window_cursor = self.cursor
            self.receiver = Receiver(history)
            self.loader = PreviewLoader()
            self.tray = QSystemTrayIcon(tray_icon(), app)
            self.menu = QMenu()
            self.status_action = self.menu.addAction("Looking for RasterMoves processes…")
            self.status_action.setEnabled(False)
            self.menu.addSeparator()
            self.menu.addAction("Open bitmap history", self.show_history)
            self.menu.addAction("Open workflow images", lambda: self.show_workflow())
            self.menu.addAction("Open archive folder", lambda: self.open_path(history.images))
            self.menu.addSeparator()
            self.mode_actions = {}
            for mode, label in (("all", "All bitmap notifications"), ("final", "Final image notifications only"),
                                ("paused", "Pause notifications (keep receiving)")):
                action = QAction(label, self.menu)
                action.setCheckable(True)
                action.setChecked(mode == self.mode)
                action.triggered.connect(lambda checked=False, value=mode: self.set_mode(value))
                self.menu.addAction(action)
                self.mode_actions[mode] = action
            self.menu.addSeparator()
            self.menu.addAction("Quit RasterMoves Tray", app.quit)
            self.tray.setContextMenu(self.menu)
            self.tray.activated.connect(self.activate)
            self.tray.messageClicked.connect(self.show_history)
            self.window = ArchiveWindow(self)
            from .moves_tree_ui import make_window
            self.workflow_window = make_window(self)
            self.popup = Popup(self)
            self.resize_timer = QTimer()
            self.resize_timer.setSingleShot(True)
            self.resize_timer.timeout.connect(self.window.render_preview)
            self.poll_timer = QTimer()
            self.poll_timer.timeout.connect(self.poll)
            self.show_timer = QTimer()
            self.show_timer.timeout.connect(self.show_next)
            self.error_count = 0
            self.tray.show()
            if not QSystemTrayIcon.isSystemTrayAvailable() or args.show_history:
                self.show_history()
            if not args.smoke_test:
                self.receiver.start()
            self.poll_timer.start(400)
            self.show_timer.start(750)
            app.aboutToQuit.connect(self.close)

        def show_workflow(self, frame=None):
            self.workflow_window.focus_frame(frame)

        def open_path(self, path):
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                QMessageBox.warning(self.window, "RasterMoves Tray", f"Cannot open {path}")

        def set_mode(self, mode):
            self.mode = mode
            self.settings.setValue("popupMode", mode)
            for key, action in self.mode_actions.items():
                action.setChecked(key == mode)
            self.window.popup_mode.blockSignals(True)
            self.window.popup_mode.setCurrentIndex(self.window.popup_mode.findData(mode))
            self.window.popup_mode.blockSignals(False)
            self.pending.clear()
            self.skipped = 0
            self.cursor = self.history.latest_id()
            self.popup.dismiss()

        def show_history(self, frame_id=None):
            # QAction.triggered supplies a bool; that is not a database ID.
            if type(frame_id) is bool:
                frame_id = None
            if frame_id is not None:
                self.window.follow.setChecked(False)
                self.window.finals.setChecked(False)
            self.window.refresh(frame_id)
            self.window.showNormal()
            self.window.raise_()
            self.window.activateWindow()

        def activate(self, reason):
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
                self.show_history()

        def poll(self):
            state = self.receiver.status()
            text = ("Connected PIDs: " + ", ".join(map(str, state.pids)) if state.pids else
                    "Waiting for RasterMoves processes…")
            if state.last_error:
                text += " · " + state.last_error
            self.status_action.setText(text)
            self.tray.setToolTip("RasterMoves Tray\n" + text)
            self.window.status.setText(text + (f" · {self.skipped} popup previews coalesced" if self.skipped else ""))
            if state.error_count != self.error_count:
                self.error_count = state.error_count
                if self.tray.isVisible() and state.last_error:
                    self.tray.showMessage("RasterMoves Tray", state.last_error, QSystemTrayIcon.MessageIcon.Warning, 5000)
            try:
                if self.mode == "paused":
                    self.cursor = self.history.latest_id()
                else:
                    self.cursor, frames, missed = self.history.since(self.cursor, limit=20,
                                                                     final_only=self.mode == "final")
                    self.skipped += missed
                    for frame in frames:
                        if len(self.pending) == self.pending.maxlen:
                            self.skipped += 1
                        self.pending.append(frame)
                latest = self.history.latest_id()
                if (self.window.isVisible() and self.window.follow.isChecked()
                        and latest != self.window_cursor):
                    self.window.refresh()
                self.window_cursor = latest
            except Exception as exc:
                self.window.status.setText(f"History unavailable ({type(exc).__name__})")

        def show_next(self):
            if self.mode == "paused" or not self.pending or self.loader.busy("popup"):
                return
            frame = self.pending.popleft()
            self.popup.show_frame(frame, len(self.pending))

        def close(self):
            self.poll_timer.stop()
            self.show_timer.stop()
            self.popup.dismiss()
            self.loader.close()
            self.workflow_window.shutdown()
            self.tray.hide()
            if not self.receiver.close():
                logging.warning("Receiver did not stop before shutdown deadline")

    app = QApplication([sys.argv[0]])
    app.setApplicationName("RasterMoves Tray")
    app.setOrganizationName("RasterMoves")
    app.setWindowIcon(tray_icon())
    app.setQuitOnLastWindowClosed(False)
    # Allow previews of the bounded large images accepted by the receiver.
    # QImageReader may still reject an image on resource exhaustion.
    QImageReader.setAllocationLimit(512)
    try:
        history = History(args.history_dir)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        QMessageBox.critical(None, "RasterMoves Tray", f"Cannot open history ({type(exc).__name__}).")
        return 1
    lock = QLockFile(str(history.root / "tray.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(None, "RasterMoves Tray", "A tray instance is already using this archive, or the lock is unavailable.")
        return 1
    try:
        controller = Controller(app, history)
        if owner is not None:
            # Tick on the GUI event loop, not in the IPC server thread.
            from .moves_supervisor import HEARTBEAT_INTERVAL
            heartbeat_timer = QTimer(app)
            heartbeat_timer.timeout.connect(owner.beat)
            heartbeat_timer.start(int(HEARTBEAT_INTERVAL * 1000))
            owner.beat()
        # Optional offscreen smoke mode runs the real Qt setup and shutdown.
        if args.smoke_test:
            def smoke():
                frames = history.recent(limit=1)
                if frames:
                    controller.show_history(frames[0].id)
                    controller.popup.show_frame(frames[0])
                def check():
                    if frames and (controller.popup.frame_id != frames[0].id or
                                   controller.popup.preview.pixmap() is None or
                                   controller.popup.preview.pixmap().isNull()):
                        app.exit(2)
                    else:
                        app.quit()
                QTimer.singleShot(1200, check)
            QTimer.singleShot(100, smoke)
        return app.exec()
    finally:
        lock.unlock()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-dir", type=Path, default=history_directory(), help="Private local PNG archive")
    parser.add_argument("--show-history", action="store_true", help="Open history on launch")
    parser.add_argument("--no-popups", action="store_true", help="Receive and archive without notifications")
    parser.add_argument("--version", action="version", version=f"RasterMoves Tray {__version__}")
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        import PySide6  # noqa: F401
    except ImportError:
        parser.exit(1, "Install the optional tray dependencies: python -m pip install 'rastermoves[tray]'\n")
    if args.smoke_test:
        # Packaging tests must not elect a real account-wide tray.
        return run_gui(args)
    from .moves_supervisor import TrayOwner
    owner = TrayOwner()
    try:
        if not owner.claim():
            logging.info("RasterMoves Tray is already running")
            return 0
        owner.start()
        return run_gui(args, owner)
    except (OSError, RuntimeError, ValueError) as exc:
        logging.error("Cannot start RasterMoves Tray (%s)", type(exc).__name__)
        return 1
    finally:
        owner.close()


if __name__ == "__main__":
    raise SystemExit(main())
