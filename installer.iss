; Inno Setup Script for LiDAR Workbench
; Target: Windows 10/11 x64 (RTX 30, 40, 50 Series Support)

#define MyAppName "LiDAR Workbench"
#define MyAppVersion "1.0"
#define MyAppPublisher "Kabelik GmbH"
#define MyAppURL "https://kabelik.at"
#define MyAppExeName "LiDAR-Workbench.exe"
#define MyAppDir "dist\LiDAR-Workbench"

[Setup]
AppId={{E68A9F21-6A72-4B43-98C1-87F95A1E1128}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
AllowNoIcons=yes
SetupIconFile=gui\assets\app_icon.ico
UninstallIconFile=gui\assets\app_icon.ico
OutputDir=dist
OutputBaseFilename=LiDAR_Workbench_Setup_v1.0_RTX30_40_50
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DiskSpanning=no
; Azure Artifact Signing (pass /Sazsign="..." via build.ps1 / build.bat, or configure azsign in Inno Setup IDE)
SignTool=azsign
SignedUninstaller=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "install_qgis_plugin"; Description: "Install Kabelik GeoDataCloud Plugin for QGIS 3 (QGIS detected)"; GroupDescription: "GIS Plugins (Optional):"; Check: IsQgisInstalled
Name: "install_arcgis_toolbox"; Description: "Install Kabelik GeoDataCloud Toolbox for ArcGIS Pro (ArcGIS Pro detected)"; GroupDescription: "GIS Plugins (Optional):"; Check: IsArcGISInstalled

[Files]
Source: "{#MyAppDir}\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion signonce
Source: "{#MyAppDir}\*.dll"; DestDir: "{app}"; Flags: ignoreversion signonce skipifsourcedoesntexist
Source: "{#MyAppDir}\*"; DestDir: "{app}"; Excludes: "{#MyAppExeName},\*.dll"; Flags: ignoreversion recursesubdirs createallsubdirs

; Always bundle GIS plugins in {app}\plugins for manual / future installation
Source: "plugins\*"; DestDir: "{app}\plugins"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist

; Auto-install QGIS 3 Plugin into the user's default QGIS profile when selected
Source: "plugins\kabelik_qgis_plugin\*"; DestDir: "{userappdata}\QGIS\QGIS3\profiles\default\python\plugins\kabelik_qgis_plugin"; Flags: ignoreversion recursesubdirs createallsubdirs; Tasks: install_qgis_plugin

; Auto-install ArcGIS Pro Python Toolbox (.pyt) into Documents\ArcGIS\Toolboxes when selected
Source: "plugins\kabelik_arcgis_toolbox\*"; DestDir: "{userdocs}\ArcGIS\Toolboxes\KabelikGeoDataCloud"; Flags: ignoreversion recursesubdirs createallsubdirs; Tasks: install_arcgis_toolbox

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[INI]
Filename: "{userappdata}\QGIS\QGIS3\profiles\default\QGIS\QGIS3.ini"; Section: "PythonPlugins"; Key: "kabelik_qgis_plugin"; String: "true"; Tasks: install_qgis_plugin

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall

[UninstallDelete]
Type: filesandordirs; Name: "{userappdata}\QGIS\QGIS3\profiles\default\python\plugins\kabelik_qgis_plugin"
Type: filesandordirs; Name: "{userdocs}\ArcGIS\Toolboxes\KabelikGeoDataCloud"

[Code]
function HasQgisProgramDir(): Boolean;
var
  FindRec: TFindRec;
  PfDir: String;
begin
  Result := False;
  PfDir := ExpandConstant('{commonpf}');
  if FindFirst(PfDir + '\QGIS*', FindRec) then
  begin
    try
      repeat
        if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then
        begin
          Result := True;
          Break;
        end;
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

function IsQgisInstalled(): Boolean;
begin
  Result :=
    DirExists(ExpandConstant('{userappdata}\QGIS\QGIS3')) or
    FileExists('C:\OSGeo4W\bin\qgis-bin.exe') or
    FileExists('C:\OSGeo4W64\bin\qgis-bin.exe') or
    HasQgisProgramDir() or
    RegKeyExists(HKLM, 'SOFTWARE\QGIS') or
    RegKeyExists(HKCU, 'SOFTWARE\QGIS');
end;

function IsArcGISInstalled(): Boolean;
begin
  Result :=
    RegKeyExists(HKLM, 'SOFTWARE\ESRI\ArcGISPro') or
    RegKeyExists(HKCU, 'SOFTWARE\ESRI\ArcGISPro') or
    FileExists(ExpandConstant('{commonpf}\ArcGIS\Pro\bin\ArcGISPro.exe')) or
    FileExists(ExpandConstant('{localappdata}\Programs\ArcGIS\Pro\bin\ArcGISPro.exe')) or
    DirExists(ExpandConstant('{userdocs}\ArcGIS'));
end;
