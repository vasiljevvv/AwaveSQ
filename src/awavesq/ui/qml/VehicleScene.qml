import QtQuick
import QtQuick3D

Item {
    id: root
    objectName: "vehicle3DScene"
    property url vehicleModelUrl: ""
    property var speakerAnchors: []
    property string selectedSpeakerId: ""
    signal speakerActivated(string speakerId)

    DesignTokens {
        id: theme
    }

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
            position: Qt.vector3d(5.8, -6.5, 4.2)
            lookAtNode: cameraTarget
            clipFar: 1000
        }

        DirectionalLight {
            eulerRotation: Qt.vector3d(-38, -28, 0)
            brightness: 1.35
        }

        Node {
            id: cameraTarget
            position: Qt.vector3d(0, 0, 0.9)
        }

        Model {
            id: vehicle
            objectName: "vehicleModel"
            source: root.vehicleModelUrl
            visible: root.vehicleModelUrl.toString().length > 0
            scale: Qt.vector3d(1, 1, 1)
        }

        Repeater3D {
            model: root.speakerAnchors
            delegate: Model {
                required property var modelData
                objectName: modelData.id
                source: "#Sphere"
                position: modelData.position
                scale: Qt.vector3d(0.0009, 0.0009, 0.0009)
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
        anchors.fill: view
        acceptedButtons: Qt.LeftButton
        onClicked: function(mouse) {
            const hit = view.pick(mouse.x, mouse.y)
            if (hit.objectHit && hit.objectHit.objectName.length > 0
                    && hit.objectHit.objectName !== "vehicleModel") {
                root.speakerActivated(hit.objectHit.objectName)
            }
        }
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(parent.width - 48, 420)
        height: 82
        radius: theme.radiusMedium
        color: theme.surfaceOverlay
        border.color: theme.borderStrong
        visible: root.vehicleModelUrl.toString().length === 0
        Column {
            anchors.centerIn: parent
            spacing: theme.space2
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "3D-модель автомобиля не назначена"
                color: theme.textPrimary
                font.pixelSize: 15
                font.weight: Font.DemiBold
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "Ожидается проверенная модель UNI-S в формате GLB / GLTF"
                color: theme.textMuted
                font.pixelSize: 11
            }
        }
    }
}
