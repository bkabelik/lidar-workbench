; Inno Setup Script for Kabelik GeoDataCloud GIS Plugins (QGIS 3 & ArcGIS Pro)
; Lightweight standalone installer for GIS users who do not need the full GPU LiDAR Workbench.

#define MyAppName "Kabelik GeoDataCloud GIS Plugins"
#define MyAppVersion "1.0"
#define MyAppPublisher "Kabelik GmbH"
#define MyAppURL "https://lidar.kabelik.at"

[Setup]
AppId={{C94B2D7A-4E19-4C81-9A25-3F1D8E70B412}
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
OutputBaseFilename=Kabelik_GeoDataCloud_GIS_Plugins_Setup_v1.0
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DiskSpanning=no
#ifdef SignBuild
SignTool=azsign
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "install_qgis_plugin"; Description: "Install Kabelik GeoDataCloud Plugin for QGIS 3 (auto-detected if present)"; GroupDescription: "Select GIS Plugins to Install:"; Check: AlwaysShowTask
Name: "install_arcgis_toolbox"; Description: "Install Kabelik GeoDataCloud Python Toolbox for ArcGIS Pro (auto-detected if present)"; GroupDescription: "Select GIS Plugins to Install:"; Check: AlwaysShowTask

[Files]
; Always copy plugins + README to {app}
Source: "plugins\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

; Install QGIS 3 Plugin directly into default QGIS profile
Source: "plugins\kabelik_qgis_plugin\*"; DestDir: "{userappdata}\QGIS\QGIS3\profiles\default\python\plugins\kabelik_qgis_plugin"; Flags: ignoreversion recursesubdirs createallsubdirs; Tasks: install_qgis_plugin

; Install ArcGIS Pro Python Toolbox (.pyt) into Documents\ArcGIS\Toolboxes
Source: "plugins\kabelik_arcgis_toolbox\*"; DestDir: "{userdocs}\ArcGIS\Toolboxes\KabelikGeoDataCloud"; Flags: ignoreversion recursesubdirs createallsubdirs; Tasks: install_arcgis_toolbox

[Icons]
Name: "{group}\GIS Plugins Guide"; Filename: "{app}\README.md"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"

[INI]
Filename: "{userappdata}\QGIS\QGIS3\profiles\default\QGIS\QGIS3.ini"; Section: "PythonPlugins"; Key: "kabelik_qgis_plugin"; String: "true"; Tasks: install_qgis_plugin

[UninstallDelete]
Type: filesandordirs; Name: "{userappdata}\QGIS\QGIS3\profiles\default\python\plugins\kabelik_qgis_plugin"
Type: filesandordirs; Name: "{userdocs}\ArcGIS\Toolboxes\KabelikGeoDataCloud"

[Code]
function AlwaysShowTask(): Boolean;
begin
  Result := True;
end;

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

procedure CurPageChanged(CurPageID: Integer);
var
  QgisFound, ArcFound: Boolean;
begin
  if CurPageID = wpSelectTasks then
  begin
    QgisFound := IsQgisInstalled();
    ArcFound := IsArcGISInstalled();
    { Auto-check detected GIS apps; leave unchecked if not detected (user can still opt in) }
    WizardForm.TasksList.Checked[1] := QgisFound;
    WizardForm.TasksList.Checked[2] := ArcFound;
  end;
end;
