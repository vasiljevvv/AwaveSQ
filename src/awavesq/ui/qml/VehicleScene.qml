import QtQuick
import QtQuick3D

Item {
    id: root
    objectName: "vehicle3DScene"
    property url vehicleModelUrl: ""
    property var speakerAnchors: []
    property string selectedSpeakerId: ""
    signal speakerActivated(string speakerId)

    Rectangle {
        anchors.fill: parent
        color: "#111820"
        radius: 12
    }

    View3D {
        id: view
        anchors.fill: parent
        anchors.margins: 1
        camera: camera
        environment: SceneEnvironment {
            backgroundMode: SceneEnvironment.Color
            clearColor: "#111820"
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

        Model {
            id: vehicle
            objectName: "vehicleModel"
            source: root.vehicleModelUrl
            visible: root.vehicleModelUrl.toString().length > 0
            scale: Qt.vector3d(1, 1, 1)
            materials: PrincipledMaterial {
                baseColor: "#566574"
                metalness: 0.42
                roughness: 0.34
            }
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
                               ? "#65d9ff" : "#f2a94b"
                    emissiveFactor: root.selectedSpeakerId === modelData.id
                                    ? Qt.vector3d(0.12, 0.42, 0.58)
                                    : Qt.vector3d(0.16, 0.07, 0.01)
                    roughness: 0.28
                }
            }
        }

    }

    Node {
        id: cameraTarget
        position: Qt.vector3d(0, 0, 0.9)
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
        radius: 10
        color: "#e61a2530"
        border.color: "#526273"
        visible: root.vehicleModelUrl.toString().length === 0
        Column {
            anchors.centerIn: parent
            spacing: 6
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "3D-модель автомобиля не назначена"
                color: "#e7edf4"
                font.pixelSize: 15
                font.weight: Font.DemiBold
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "Загрузите проверенную модель UNI-S в формате GLB / GLTF"
                color: "#9eacba"
                font.pixelSize: 11
            }
        }
    }
}
