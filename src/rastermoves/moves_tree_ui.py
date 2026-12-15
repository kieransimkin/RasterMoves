"""Qt workflow browser; every costly archive query and decode runs off the GUI thread."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from .moves_composite import Tree, compose, world_preview, run_key, group_key


def make_window(owner):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLabel,
                                  QTreeWidget, QTreeWidgetItem, QSplitter, QPushButton,
                                  QSizePolicy, QFileDialog)

    role = Qt.ItemDataRole.UserRole

    def query(history, key, selection, *, export=None):
        choices = history.workflow_keys()
        if not key and choices:
            key = choices[0][0]
        tree = Tree.read(history, key) if key else Tree()
        canvas = None
        if selection and selection[0] == "depth":
            image, note = world_preview(tree, selection[1])
        else:
            if selection and selection[0] in {"node", "group"}:
                node = tree.nodes.get(selection[1])
                canvas = (node.groups.get(selection[2]) if selection[0] == "group" else node.preferred()) if node else None
            if canvas is None and tree.nodes:
                node = max(tree.nodes.values(), key=lambda n: max((c.last_id for c in n.groups.values()), default=0))
                canvas = node.preferred()
                selection = ("node", node.id)
            image = compose(canvas, None if export else (1600, 1000)) if canvas else None
            note = (f"{canvas.size[0]} × {canvas.size[1]} · {canvas.status}" if canvas else "Waiting for bitmap fragments")
        if export:
            if image is None or selection[0] == "depth":
                raise ValueError("Select an image canvas for native-resolution export")
            image.save(export, format="PNG")
            return None
        data = None
        if image is not None:
            buffer = BytesIO()
            image.save(buffer, "PNG")
            data = buffer.getvalue()
        return choices, key, tree, selection, data, note

    class WorkflowWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("RasterMoves · Workflow images")
            self.resize(1150, 780)
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moves-workflow")
            self.future = None
            self.generation = 0
            self.dirty = True
            self.key = None
            self.selection = None
            self.items = {}
            self.last_seen = -1
            self.closed = False
            layout = QVBoxLayout(self)
            controls = QHBoxLayout()
            self.runs = QComboBox()
            self.runs.currentIndexChanged.connect(self.choose_run)
            controls.addWidget(self.runs, 1)
            refresh = QPushButton("Refresh")
            refresh.clicked.connect(self.invalidate)
            controls.addWidget(refresh)
            export = QPushButton("Export canvas PNG…")
            export.clicked.connect(self.export)
            controls.addWidget(export)
            layout.addLayout(controls)
            split = QSplitter(Qt.Orientation.Horizontal)
            self.tree = QTreeWidget()
            self.tree.setHeaderLabels(["Image hierarchy", "State"])
            self.tree.currentItemChanged.connect(self.choose_item)
            split.addWidget(self.tree)
            self.preview = QLabel("Waiting for workflow images")
            self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.preview.setMinimumSize(300, 240)
            self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.preview.setStyleSheet("background:#252c35;color:#e9eef3;")
            split.addWidget(self.preview)
            split.setStretchFactor(1, 2)
            layout.addWidget(split, 1)
            self.note = QLabel("")
            self.note.setTextFormat(Qt.TextFormat.PlainText)
            self.note.setWordWrap(True)
            layout.addWidget(self.note)
            self.pixmap = None
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(500)

        def invalidate(self):
            self.dirty = True
            self.generation += 1

        def choose_run(self, _):
            key = self.runs.currentData()
            if key and key != self.key:
                self.key = key
                self.selection = None
                self.invalidate()

        def choose_item(self, item, _):
            if item is not None:
                # Store the original hashable Python selection rather than
                # relying on Qt's QVariant conversion of nested tuples.
                selection = self.items.get(item.data(0, role))
                if selection and selection != self.selection:
                    self.selection = selection
                    self.invalidate()

        def focus_frame(self, frame=None):
            if frame is not None:
                self.key = run_key(frame)
                self.selection = ("group", group_key(frame)[0], group_key(frame))
            self.invalidate()
            self.showNormal()
            self.raise_()
            self.activateWindow()

        def render_tree(self, tree):
            self.tree.blockSignals(True)
            self.tree.clear()
            self.items = {}
            items = {}
            selected = None

            def add(parent, label, status, value=None):
                nonlocal selected
                item = QTreeWidgetItem([label, status])
                if parent is None:
                    self.tree.addTopLevelItem(item)
                else:
                    parent.addChild(item)
                if value:
                    index = len(self.items)
                    self.items[index] = value
                    item.setData(0, role, index)
                    if value == self.selection:
                        selected = item
                return item

            # Resolve the first available parent, with cycle protection and
            # explicit text for all additional DAG edges/missing ancestors.
            def ensure(name, visiting=frozenset()):
                if name in items:
                    return items[name]
                node = tree.nodes[name]
                parent = None
                for p in node.parents:
                    if p in tree.nodes and p not in visiting and p != name:
                        parent = ensure(p, visiting | {name})
                        break
                if name in items:
                    return items[name]
                preferred = node.preferred()
                status = preferred.status if preferred else "Waiting"
                item = add(parent, node.title, status, ("node", name))
                if node.parents:
                    item.setToolTip(0, "Parents: " + ", ".join(node.parents))
                items[name] = item
                for key, canvas in node.groups.items():
                    add(item, canvas.title, canvas.status, ("group", name, key))
                return item

            for name in tree.nodes:
                ensure(name)
            depths = sorted({n.zoom for n in tree.nodes.values() if n.zoom is not None and n.world})
            if depths:
                world = add(None, "World coverage by zoom", "Registered regions")
                for z in depths:
                    add(world, f"{z:g}×", "Coverage mosaic", ("depth", z))
                world.setExpanded(True)
            if selected:
                p = selected.parent()
                while p:
                    p.setExpanded(True)
                    p = p.parent()
                self.tree.setCurrentItem(selected)
                self.tree.scrollToItem(selected)
            self.tree.blockSignals(False)

        def tick(self):
            if self.closed:
                return
            if self.future is not None and self.future.done():
                future, generation, exporting = self.future, self.request_generation, self.exporting
                self.future = None
                try:
                    result = future.result()
                    if exporting:
                        self.note.setText("Canvas exported. Provisional mosaics may contain gaps or unblended seams.")
                    elif generation == self.generation:
                        choices, key, tree, selection, data, note = result
                        self.key, self.selection = key, selection
                        self.runs.blockSignals(True)
                        self.runs.clear()
                        for run, frame in choices:
                            meta = frame.metadata
                            w = meta.get("workflow")
                            label = w["label"] if w else meta["operation"]
                            self.runs.addItem(f"{label} · {run.split('/')[-1][-12:]}", run)
                        self.runs.setCurrentIndex(self.runs.findData(key))
                        self.runs.blockSignals(False)
                        self.render_tree(tree)
                        self.pixmap = QPixmap.fromImage(QImage.fromData(data, "PNG")) if data else None
                        self.display()
                        self.note.setText(note)
                        self.last_seen = self.request_cursor
                except Exception as exc:
                    self.note.setText(f"Workflow preview unavailable: {type(exc).__name__}")
            if not self.isVisible() or self.future is not None:
                return
            # The existing tray cursor advances independently of notification
            # filtering. Compare it rather than scanning SQLite on the UI thread.
            if self.dirty or self.last_seen != owner.window_cursor:
                self.dirty = False
                self.request_generation = self.generation
                self.request_cursor = owner.window_cursor
                self.exporting = False
                self.future = self.executor.submit(query, owner.history, self.key, self.selection)

        def export(self):
            if self.future is not None or not self.key or not self.selection or self.selection[0] == "depth":
                self.note.setText("Select a canvas (not world coverage) and wait for the preview.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Export canvas", "canvas.png", "PNG images (*.png)")
            if path:
                self.request_generation = self.generation
                self.exporting = True
                self.future = self.executor.submit(query, owner.history, self.key, self.selection, export=path)

        def display(self):
            if self.pixmap and not self.pixmap.isNull():
                self.preview.setPixmap(self.pixmap.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                         Qt.TransformationMode.SmoothTransformation))
            else:
                self.preview.setText("Waiting for workflow images")

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self.display()

        def closeEvent(self, event):
            event.ignore()
            self.hide()

        def shutdown(self):
            self.closed = True
            self.timer.stop()
            self.executor.shutdown(wait=False, cancel_futures=True)

    return WorkflowWindow()
