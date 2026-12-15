"""QGIS 3.x Plugin controller for Kabelik GeoDataCloud."""

from qgis.PyQt.QtWidgets import QAction


class KabelikCloudPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None

    def initGui(self):
        self.action = QAction("Publish to Kabelik GeoDataCloud", self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToWebMenu("&Kabelik GeoDataCloud", self.action)

    def unload(self):
        if self.action:
            self.iface.removePluginWebMenu("&Kabelik GeoDataCloud", self.action)
            self.iface.removeToolBarIcon(self.action)

    def run(self):
        from .publish_dialog import KabelikPublishDialog
        dlg = KabelikPublishDialog(self.iface)
        dlg.exec_()
