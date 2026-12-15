"""QGIS Plugin entry point for Kabelik GeoDataCloud Publisher."""


def classFactory(iface):
    from .plugin import KabelikCloudPlugin
    return KabelikCloudPlugin(iface)
