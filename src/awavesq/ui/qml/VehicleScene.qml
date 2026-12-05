import QtQuick
import QtQuick3D
import QtQuick3D.AssetUtils

Item {
    id: root
    objectName: "vehicle3DScene"
    property url vehicleModelUrl: ""
    property var speakerAnchors: []
    property string selectedSpeakerId: ""
    property string vehicleLoadError: ""
    property string vehicleLoadStatus: "empty"
    property real cameraYaw: 42
    property real cameraPitch: 23
    property real zoomFactor: 1.0
    signal speakerActivated(string speakerId)

    function zoomBy(factor) {
        zoomFactor = Math.max(0.65, Math.min(1.8, zoomFactor * factor))
    }

    function resetView() {
        cameraYaw = 42
        cameraPitch = 23
        zoomFactor = 1.0
    }

    DesignTokens { id: theme }

    Rectangle {
        anchors.fill: parent
        color: theme.canvas
        radius: theme.radiusLarge
    }

    View3D {
        id: view
        anchors.fill: parent
        anchors.margins: 1
        camera: camera
        environment: SceneEnvironment {
            backgroundMode: SceneEnvironment.Color
            clearColor: theme.canvas
        }

        PerspectiveCamera {
            id: camera
            position: Qt.vector3d(
                Math.sin(root.cameraYaw * Math.PI / 180) * 8.5 / root.zoomFactor,
                0.85 + Math.sin(root.cameraPitch * Math.PI / 180) * 8.5 / root.zoomFactor,
                -Math.cos(root.cameraYaw * Math.PI / 180) * 8.5 / root.zoomFactor
            )
            lookAtNode: cameraTarget
            clipFar: 1000
        }

        DirectionalLight {
            eulerRotation: Qt.vector3d(-38, -28, 0)
            brightness: 1.35
        }

        Node {
            id: cameraTarget
            position: Qt.vector3d(0, 0.85, 0)
        }

        RuntimeLoader {
            id: vehicle
            objectName: "vehicleModel"
            source: root.vehicleModelUrl
            visible: status === RuntimeLoader.Success
            onStatusChanged: {
                root.vehicleLoadStatus = status === RuntimeLoader.Success ? "success"
                        : status === RuntimeLoader.Error ? "error" : "loading"
                root.vehicleLoadError = status === RuntimeLoader.Error
                        ? errorString : ""
            }
        }

        Repeater3D {
            model: root.speakerAnchors
            delegate: Model {
                required property var modelData
                objectName: modelData.id
                source: "#Sphere"
                position: modelData.position
                scale: modelData.enabled
                       ? Qt.vector3d(0.00035, 0.00035, 0.00035)
                       : Qt.vector3d(0.00022, 0.00022, 0.00022)
                materials: PrincipledMaterial {
                    baseColor: root.selectedSpeakerId === modelData.id
                               ? theme.speakerSelected : theme.speakerIdle
                    emissiveFactor: root.selectedSpeakerId === modelData.id
                                    ? theme.speakerSelectedGlow : theme.speakerIdleGlow
                    roughness: 0.28
                }
            }
        }
    }

    MouseArea {
        id: cameraMouse
        anchors.fill: view
        acceptedButtons: Qt.LeftButton
        property real lastX: 0
        property real lastY: 0
        property bool dragged: false
        cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
        onPressed: function(mouse) {
            lastX = mouse.x
            lastY = mouse.y
            dragged = false
        }
        onPositionChanged: function(mouse) {
            if (!pressed)
                return
            const dx = mouse.x - lastX
            const dy = mouse.y - lastY
            if (Math.abs(dx) + Math.abs(dy) > 2)
                dragged = true
            if (dragged) {
                root.cameraYaw = Math.max(-180, Math.min(180, root.cameraYaw + dx * 0.45))
                root.cameraPitch = Math.max(8, Math.min(62, root.cameraPitch - dy * 0.35))
            }
            lastX = mouse.x
            lastY = mouse.y
        }
        onWheel: function(wheel) {
            root.zoomBy(wheel.angleDelta.y > 0 ? 1.1 : 1 / 1.1)
            wheel.accepted = true
        }
        onClicked: function(mouse) {
            if (dragged)
                return
            const hit = view.pick(mouse.x, mouse.y)
            if (hit.objectHit && hit.objectHit.objectName.length > 0
                    && hit.objectHit.objectName !== "vehicleModel") {
                root.speakerActivated(hit.objectHit.objectName)
            }
        }
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 440)
        height: messageColumn.implicitHeight + 28
        radius: theme.radiusMedium
        color: theme.surfaceOverlay
        border.color: theme.borderStrong
        visible: root.vehicleModelUrl.toString().length === 0
                 || root.vehicleLoadError.length > 0
        Column {
            id: messageColumn
            anchors.centerIn: parent
            width: parent.width - 28
            spacing: theme.space2
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: root.vehicleLoadError.length > 0
                      ? "Не удалось загрузить модель автомобиля"
                      : "3D-модель автомобиля не назначена"
                color: theme.textPrimary
                font.pixelSize: 15
                font.weight: Font.DemiBold
            }
            Text {
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.Wrap
                text: root.vehicleLoadError.length > 0
                      ? root.vehicleLoadError
                      : "Загрузите готовую модель SUV в формате GLB"
                color: theme.textMuted
                font.pixelSize: 11
            }
        }
    }
}
