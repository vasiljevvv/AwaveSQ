import QtQuick

Rectangle {
    id: root
    property color fillColor: theme.surface
    property color outlineColor: theme.border
    property int cornerRadius: theme.radiusMedium
    default property alias contentData: content.data

    DesignTokens {
        id: theme
    }

    color: root.fillColor
    radius: root.cornerRadius
    border.width: 1
    border.color: root.outlineColor

    Item {
        id: content
        anchors.fill: parent
        anchors.margins: theme.space4
    }
}