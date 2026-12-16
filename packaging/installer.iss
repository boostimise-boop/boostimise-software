; Inno Setup script: packs dist\<name> into one <name>-Setup-<version>.exe.
; Run build.bat, which passes the name, version, publisher and folders below from core/theme.py.
;
; By default it installs for the current user only (%LOCALAPPDATA%\Programs\Boostimise), so no
; administrator password is needed; the first page lets an administrator install for everyone.
; Settings and the sign-in are in %LOCALAPPDATA%\BoostimiseEnhancer and
; survive updates and uninstalling.

#ifndef AppName
  #error Run build.bat instead of compiling this script directly.
#endif
#define AppExe AppName + ".exe"

[Setup]
; Never change AppId: it is how a new version's setup finds and updates the installed one.
AppId={{7B1D4E52-9A3C-4F68-B0E7-5C2A8D91F3A6}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppCopyright=(c) {#AppPublisher}
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoCompany={#AppPublisher}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename={#AppName}-Setup-{#AppVersion}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; An update replaces the whole program folder, so no file of the old version is left mixed in.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppUserModelId}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "{#AppUserModelId}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; an update from inside the app (core/updater.py) is silent: start the new version again
Filename: "{app}\{#AppExe}"; Flags: nowait skipifnotsilent
