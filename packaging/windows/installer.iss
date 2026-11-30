; Inno Setup 6 script of CardioPyTomo (Phase 4): per-user x64 installer of the PyInstaller one-folder build.
;
;   ISCC /DAppVersion=0.1.0 packaging\windows\installer.iss
;
; Optional defines: SourceDir (one-folder build, default ..\..\dist\CardioPyTomo), OutputDir (default ..\..\dist),
; IconFile (default ..\..\build\icons\cardiopytomo.ico, made by packaging\make_icons.py). packaging\windows\
; build_windows.ps1 passes all of them. Pinned compiler: Inno Setup 6.7.4 (see get_innosetup.ps1).
;
; Installs for the current user without administrator rights ({autopf} = %LOCALAPPDATA%\Programs); the
; dialog override still lets an administrator install for all users. Uninstalling removes the installed files
; and shortcuts only: the user's preferences (registry, HKCU\Software\GamezConZ\CardioPyTomo) and logs
; (%LOCALAPPDATA%\CardioPyTomo) are kept on purpose.

#ifndef AppVersion
  #error Define the version: ISCC /DAppVersion=x.y.z installer.iss
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\CardioPyTomo"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif
#ifndef IconFile
  #define IconFile "..\..\build\icons\cardiopytomo.ico"
#endif
#define AppName "CardioPyTomo"
#define AppExe "CardioPyTomo.exe"
#define Disclaimer "EXPERIMENTAL / RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS"

[Setup]
; Fixed forever: Windows identifies installed versions (upgrades, uninstall) by this id.
AppId={{C4FD0567-3C62-40D7-B7B5-F1C2E99F54A0}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=GamezConZ
AppPublisherURL=https://github.com/GamezConZ/CardioPyTomo
AppSupportURL=https://github.com/GamezConZ/CardioPyTomo/issues
AppComments=SPECT reconstruction and cardiac reorientation. {#Disclaimer}
VersionInfoVersion={#AppVersion}
VersionInfoDescription={#AppName} installer. {#Disclaimer}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; dialog: an administrator may choose to install for all users; commandline: /CURRENTUSER and /ALLUSERS
PrivilegesRequiredOverridesAllowed=commandline dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1809: the oldest version Qt 6 supports
MinVersion=10.0.17763
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LicenseFile=..\..\LICENSE
InfoBeforeFile=disclaimer.txt
OutputDir={#OutputDir}
OutputBaseFilename={#AppName}-{#AppVersion}-win64-setup
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName} {#AppVersion}
WizardStyle=modern

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An upgrade replaces the whole run-time folder: no library of the previous version is left behind.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; Comment: "{#Disclaimer}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Comment: "{#Disclaimer}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
