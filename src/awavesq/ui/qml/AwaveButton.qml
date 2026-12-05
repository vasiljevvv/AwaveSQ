import QtQuick

Item {
    id: root
    property string text: ""
    property bool emphasized: false
    property bool enabled: true
    signal clicked()
    implicitWidth: label.implicitWidth + 32
    implicitHeight: 38
    opacity: enabled ? 1.0 : 0.45

    Rectangle {
        anchors.fill: parent
        radius: 8
        color: root.emphasized ? "#48c4c7" : "#172536"
        border.width: root.emphasized ? 0 : 1
        border.color: "#35495e"
    }
    Text {
        id: label
        anchors.centerIn: parent
        text: root.text
        color: root.emphasized ? "#07161b" : "#e8eef5"
        font.pixelSize: 13
        font.weight: Font.DemiBold
    }
    MouseArea {
        anchors.fill: parent
        enabled: root.enabled
        cursorShape: Qt.PointingHandCursor
        onClicked: root.clicked()
    }
}