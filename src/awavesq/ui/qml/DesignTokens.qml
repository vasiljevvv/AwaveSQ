import QtQuick

QtObject {
    readonly property color canvas: "#0b1118"
    readonly property color surface: "#111c28"
    readonly property color surfaceRaised: "#172536"
    readonly property color surfaceOverlay: "#e6192838"
    readonly property color border: "#2b3c50"
    readonly property color borderStrong: "#526a83"
    readonly property color textPrimary: "#f1f5f9"
    readonly property color textSecondary: "#c4d0dc"
    readonly property color textMuted: "#91a2b5"
    readonly property color accent: "#48c4c7"
    readonly property color accentStrong: "#67dce0"
    readonly property color danger: "#d87973"
    readonly property color speakerIdle: "#f0aa4c"
    readonly property color speakerSelected: "#65d9ff"
    readonly property vector3d speakerIdleGlow: Qt.vector3d(0.16, 0.07, 0.01)
    readonly property vector3d speakerSelectedGlow: Qt.vector3d(0.12, 0.42, 0.58)

    readonly property int space1: 4
    readonly property int space2: 8
    readonly property int space3: 12
    readonly property int space4: 16
    readonly property int space5: 24
    readonly property int radiusSmall: 6
    readonly property int radiusMedium: 10
    readonly property int radiusLarge: 12
}