; AwaveSQ Windows installer definition. Build the application first with installer\build_windows.ps1.
#define AppName "AwaveSQ"
#define AppVersion "2.0.0"
#define AppPublisher "AwaveSQ"
#define AppExeName "AwaveSQ.exe"

[Setup]
AppId={{8E4B48A2-3E18-4B3B-9D8A-8E1B9BDB6A20}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\AwaveSQ
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist\installer
OutputBaseFilename=AwaveSQ-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}

[Files]
Source: "..\dist\AwaveSQ\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\AwaveAlign\*"; DestDir: "{app}\AwaveAlign"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "install_local_agent.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion

[Icons]
Name: "{group}\AwaveSQ"; Filename: "{app}\{#AppExeName}"
Name: "{group}\Awave Align"; Filename: "{app}\AwaveAlign\AwaveAlign.exe"
Name: "{autodesktop}\AwaveSQ"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon
Name: "{autodesktop}\Awave Align"; Filename: "{app}\AwaveAlign\AwaveAlign.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные задачи:"

[Run]
; App installation is independent of model download success.
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\install_local_agent.ps1"""; StatusMsg: "Запуск установки локального AI-агента AwaveSQ..."; Flags: nowait skipifsilent runhidden

[UninstallDelete]
Type: files; Name: "{app}\installer\install_local_agent.ps1"
