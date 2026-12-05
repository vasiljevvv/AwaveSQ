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
                clip: true

                Column {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.top: parent.top
                    anchors.topMargin: Math.max(52, (parent.height - 610) / 2)
                    width: Math.min(parent.width - 72, 820)
                    spacing: 16

                    Text {
                        text: "Рабочее пространство"
                        color: theme.textPrimary
                        font.pixelSize: 26
                        font.weight: Font.DemiBold
                    }
                    Text {
                        text: "Настройка автомобильной аудиосистемы Awave A10D"
                        color: theme.textMuted
                        font.pixelSize: 12
                    }

                    Rectangle {
                        width: parent.width
                        height: 174
                        radius: 13
                        color: theme.surface
                        border.color: theme.border
                        Row {
                            anchors.fill: parent
                            anchors.margins: 20
                            spacing: 20
                            Rectangle {
                                width: 5
                                height: parent.height
                                radius: 3
                                color: theme.accent
                            }
                            Column {
                                width: parent.width - 185
                                anchors.verticalCenter: parent.verticalCenter
                                spacing: 9
                                Text {
                                    text: "НАЧАЛО РАБОТЫ"
                                    color: theme.accentStrong
                                    font.pixelSize: 9
                                    font.weight: Font.Bold
                                    font.letterSpacing: 1.1
                                }
                                Text {
                                    text: "Создайте проект настройки"
                                    color: theme.textPrimary
                                    font.pixelSize: 18
                                    font.weight: Font.DemiBold
                                }
                                Text {
                                    text: "Укажите число каналов DSP, назначьте динамики и загрузите целевую кривую. Конфигурация станет основой измерений и расчётов."
                                    color: theme.textMuted
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    width: parent.width
                                }
                            }
                            Item { width: 1; height: 1 }
                            AwaveButton {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "Создать проект"
                                emphasized: true
                                onClicked: root.createProjectRequested()
                            }
                        }
                    }

                    Text {
                        text: "ПОСЛЕДОВАТЕЛЬНОСТЬ НАСТРОЙКИ"
                        color: theme.textMuted
                        font.pixelSize: 9
                        font.weight: Font.DemiBold
                        font.letterSpacing: 1
                    }

                    Row {
                        width: parent.width
                        spacing: 12
                        Repeater {
                            model: [
                                { number: "01", title: "Измерения", detail: "MMM · Sweep", glyph: "⌁" },
                                { number: "02", title: "Настройка DSP", detail: "Кроссоверы · AutoEQ", glyph: "≋" },
                                { number: "03", title: "Контроль", detail: "Фаза · Временное согласование", glyph: "⌗" }
                            ]
                            delegate: Rectangle {
                                required property var modelData
                                width: (parent.width - 24) / 3
                                height: 104
                                radius: 10
                                color: "#111c28"
                                border.color: theme.border
                                Column {
                                    anchors.fill: parent
                                    anchors.margins: 14
                                    spacing: 7
                                    Row {
                                        width: parent.width
                                        Text {
                                            text: modelData.number
                                            color: theme.accentStrong
                                            font.pixelSize: 10
                                            font.weight: Font.Bold
                                        }
                                        Item { width: parent.width - 42; height: 1 }
                                        Text {
                                            text: modelData.glyph
                                            color: theme.textMuted
                                            font.pixelSize: 17
                                        }
                                    }
                                    Text {
                                        text: modelData.title
                                        color: theme.textPrimary
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }
                                    Text {
                                        text: modelData.detail
                                        color: theme.textMuted
                                        font.pixelSize: 10
                                        wrapMode: Text.WordWrap
                                        width: parent.width
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        text: "Физическое подключение DSP и измерительного микрофона будет проверяться отдельно. Программный статус не подтверждает работу оборудования."
                        color: theme.textMuted
                        font.pixelSize: 10
                        wrapMode: Text.WordWrap
                        width: parent.width
                    }
                }
            }
        }
    }
}