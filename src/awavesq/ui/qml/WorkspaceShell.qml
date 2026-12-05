import QtQuick

Item {
    id: root
    objectName: "workspaceShell"
    property string currentPage: "vehicle"
    property string projectName: "Новый проект"
    property string connectionState: "Устройства не проверены"
    signal pageRequested(string pageId)
    signal createProjectRequested()

    DesignTokens { id: theme }

    Rectangle { anchors.fill: parent; color: theme.canvas }

    Row {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            width: 218
            height: parent.height
            color: "#0e1722"
            border.color: "#263648"
            border.width: 1

            Column {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 18

                Row {
                    spacing: 10
                    Rectangle {
                        width: 34; height: 34; radius: 9
                        color: "#183c46"
                        Text { anchors.centerIn: parent; text: "A"; color: "#70e0df"; font.pixelSize: 21; font.weight: Font.Bold }
                    }
                    Column {
                        spacing: 1
                        Text { text: "AWAVE"; color: "#f1f5f9"; font.pixelSize: 14; font.weight: Font.Bold }
                        Text { text: "S Q  /  DSP WORKSPACE"; color: theme.textMuted; font.pixelSize: 8; font.letterSpacing: 1.1 }
                    }
                }

                Rectangle { width: parent.width; height: 1; color: theme.border }

                Text { text: "РАБОЧЕЕ ПРОСТРАНСТВО"; color: theme.textMuted; font.pixelSize: 9; font.weight: Font.DemiBold; font.letterSpacing: 1 }

                Repeater {
                    model: [
                        { id: "vehicle", label: "Автомобиль", glyph: "◈" },
                        { id: "measure", label: "Измерения", glyph: "⌁" },
                        { id: "tuning", label: "Настройка DSP", glyph: "≋" },
                        { id: "analysis", label: "Анализ", glyph: "⌗" }
                    ]
                    delegate: Rectangle {
                        required property var modelData
                        width: parent.width
                        height: 42
                        radius: 8
                        color: root.currentPage === modelData.id ? "#1b3444" : "transparent"
                        border.width: root.currentPage === modelData.id ? 1 : 0
                        border.color: "#31566a"
                        Row {
                            anchors.fill: parent
                            anchors.leftMargin: 12
                            spacing: 12
                            Text { anchors.verticalCenter: parent.verticalCenter; text: modelData.glyph; color: root.currentPage === modelData.id ? theme.accentStrong : theme.textMuted; font.pixelSize: 18 }
                            Text { anchors.verticalCenter: parent.verticalCenter; text: modelData.label; color: root.currentPage === modelData.id ? theme.textPrimary : theme.textSecondary; font.pixelSize: 12; font.weight: root.currentPage === modelData.id ? Font.DemiBold : Font.Normal }
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: { root.currentPage = modelData.id; root.pageRequested(modelData.id) }
                        }
                    }
                }

                Item { width: 1; height: 1; Layout.fillHeight: true }

                Rectangle { width: parent.width; height: 1; color: theme.border }
                Text { text: "СИСТЕМА"; color: theme.textMuted; font.pixelSize: 9; font.weight: Font.DemiBold; font.letterSpacing: 1 }
                Text { text: "Awave A10D  ·  до 8 каналов"; color: theme.textSecondary; font.pixelSize: 10 }
                Text { text: root.connectionState; color: theme.textMuted; font.pixelSize: 10; wrapMode: Text.WordWrap; width: parent.width }
            }
        }

        Column {
            width: parent.width - 218
            height: parent.height
            spacing: 0

            Rectangle {
                width: parent.width
                height: 62
                color: "#101a26"
                border.color: theme.border
                Row {
                    anchors.fill: parent
                    anchors.leftMargin: 24
                    anchors.rightMargin: 24
                    Text { anchors.verticalCenter: parent.verticalCenter; text: root.projectName; color: theme.textPrimary; font.pixelSize: 14; font.weight: Font.DemiBold }
                    Item { width: parent.width - 400; height: 1 }
                    Text { anchors.verticalCenter: parent.verticalCenter; text: "ПРОЕКТ НЕ СОХРАНЁН"; color: "#d8ad67"; font.pixelSize: 9; font.weight: Font.DemiBold; font.letterSpacing: 0.7 }
                }
            }

            Item {
                width: parent.width
                height: parent.height - 62

                Column {
                    anchors.centerIn: parent
                    width: Math.min(parent.width - 72, 660)
                    spacing: 14
                    Text { text: "Рабочее пространство"; color: theme.textPrimary; font.pixelSize: 25; font.weight: Font.DemiBold }
                    Text { text: "Выберите этап работы или создайте проект автомобильной аудиосистемы."; color: theme.textMuted; font.pixelSize: 12; wrapMode: Text.WordWrap; width: parent.width }

                    Rectangle {
                        width: parent.width
                        height: 154
                        radius: 12
                        color: theme.surface
                        border.color: theme.border
                        Column {
                            anchors.fill: parent
                            anchors.margins: 18
                            spacing: 10
                            Text { text: "НАЧАЛО РАБОТЫ"; color: theme.accentStrong; font.pixelSize: 9; font.weight: Font.Bold; font.letterSpacing: 1 }
                            Text { text: "Создайте проект настройки"; color: theme.textPrimary; font.pixelSize: 17; font.weight: Font.DemiBold }
                            Text { text: "Укажите конфигурацию DSP и назначьте динамики на схеме автомобиля. Измерения и расчёты станут доступны после настройки проекта."; color: theme.textMuted; font.pixelSize: 11; wrapMode: Text.WordWrap; width: parent.width }
                            AwaveButton {
                                text: "Создать проект"
                                emphasized: true
                                onClicked: root.createProjectRequested()
                            }
                        }
                    }

                    Row {
                        spacing: 10
                        Repeater {
                            model: [
                                { title: "01  ИЗМЕРЕНИЯ", detail: "MMM и Sweep" },
                                { title: "02  НАСТРОЙКА", detail: "Кроссоверы и AutoEQ" },
                                { title: "03  ПРОВЕРКА", detail: "Фаза и согласование" }
                            ]
                            delegate: Rectangle {
                                required property var modelData
                                width: (parent.width - 20) / 3
                                height: 72
                                radius: 9
                                color: "#111c28"
                                border.color: "#27394b"
                                Column {
                                    anchors.fill: parent
                                    anchors.margins: 11
                                    spacing: 6
                                    Text { text: modelData.title; color: "#8fa5b9"; font.pixelSize: 8; font.weight: Font.DemiBold; font.letterSpacing: 0.5 }
                                    Text { text: modelData.detail; color: "#d7e1eb"; font.pixelSize: 10 }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}