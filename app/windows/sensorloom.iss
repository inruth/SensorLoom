; Windows installer (Inno Setup 6), built by app\release.ps1 -Installer from the unpacked bundle.
; Everything goes into one folder: the program, and what setup.ps1 -SelfContained downloads (venvs\,
; tools\). No administrator rights. The uninstaller removes all of it and asks about your data.
;
; Silent use: setup.exe /VERYSILENT /DIR=... [/TASKS=rig] [/NOSETUP] ; unins000.exe /VERYSILENT [/DELETEDATA]

#define Numbers Copy(Version, 1, Pos("-", Version + "-") - 1)

[Setup]
AppId=SensorloomStudio
AppName=Sensorloom Studio
AppVersion={#Version}
AppVerName=Sensorloom Studio {#Version}
AppPublisher=Sensorloom
AppPublisherURL=https://github.com/inruth/SensorLoom
VersionInfoVersion={#Numbers}
DefaultDirName={code:DefaultDir}
DefaultGroupName=Sensorloom
DisableProgramGroupPage=yes
DisableDirPage=no
UsePreviousAppDir=yes
DirExistsWarning=no
PrivilegesRequired=lowest
; Inno Setup 6.7 and later block folder links made without administrator rights, also in every program
; Setup starts: uv (its Python) and runs both use such links. The guard is for elevated installers.
#if Ver >= 0x06070000
RedirectionGuard=no
#endif
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#Stage}\LICENSE
SetupIconFile=sensorloom.ico
UninstallDisplayIcon={app}\app\windows\sensorloom.ico
UninstallDisplayName=Sensorloom Studio
ExtraDiskSpaceRequired=8000000000
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Messages]
WelcomeLabel2=This installs [name/ver] for your user.%n%nAt the end it downloads PyTorch, COLMAP and ffmpeg: several GB, so it can take a while. An internet connection is needed.
ConfirmUninstall=Remove %1 with the Python environments and tools it downloaded?%n%nYour recordings and results are kept unless you choose otherwise in the next step.

[Tasks]
Name: rig; Description: "Sensor rigs: LiDAR, camera and IMU recordings (ROS bags; ROS itself is not needed)"; Flags: unchecked
Name: desktopicon; Description: "Desktop shortcut"; Flags: unchecked

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Dirs]
Name: "{app}\data\in"; Flags: uninsneveruninstall
Name: "{app}\data\out"; Flags: uninsneveruninstall

[Icons]
Name: "{userprograms}\Sensorloom Studio"; Filename: "{app}\bin\loom-studio.exe"; WorkingDir: "{app}"; IconFilename: "{app}\app\windows\sensorloom.ico"
Name: "{userdesktop}\Sensorloom Studio"; Filename: "{app}\bin\loom-studio.exe"; WorkingDir: "{app}"; IconFilename: "{app}\app\windows\sensorloom.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\bin\loom-studio.exe"; WorkingDir: "{app}"; Description: "Start Sensorloom Studio"; Flags: postinstall nowait skipifsilent

[Code]
var
  DeleteData: Boolean;

{ OpenCV and others cannot open files in a folder with letters like e-acute: not in the home folder of such a name }
function DefaultDir(Param: String): String;
var
  I: Integer;
begin
  Result := ExpandConstant('{%USERPROFILE}\sensorloom');
  for I := 1 to Length(Result) do
    if Ord(Result[I]) > 127 then begin
      Result := ExpandConstant('{sd}\sensorloom');
      Exit;
    end;
end;

function HasParam(Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Name) = 0 then
      Result := True;
end;

function IsEmptyDir(Dir: String): Boolean;
var
  F: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Dir) + '*', F) then
  try
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then
        Result := False;
    until not FindNext(F);
  finally
    FindClose(F);
  end;
end;

{ The uninstaller removes folders by name, so never install into a folder with other things in it. }
function DirProblem(Dir: String): String;
begin
  Result := '';
  if DirExists(AddBackslash(Dir) + '.git') then
    Result := 'This folder is a git checkout. Choose another one.'
  else if DirExists(Dir) and not IsEmptyDir(Dir) and not FileExists(AddBackslash(Dir) + 'VERSION') and not FileExists(AddBackslash(Dir) + 'data\.sensorloom') then
    Result := 'This folder already has other files in it. Choose an empty or new folder.';
end;

function NextButtonClick(Page: Integer): Boolean;
var
  P: String;
begin
  Result := True;
  { silent: PrepareToInstall says it, in the log }
  if (Page = wpSelectDir) and not WizardSilent then begin
    P := DirProblem(WizardDirValue);
    if P <> '' then begin
      MsgBox(P, mbError, MB_OK);
      Result := False;
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := DirProblem(WizardDirValue);
end;

procedure CurStepChanged(Step: TSetupStep);
var
  Args: String;
  Code: Integer;
begin
  if Step <> ssPostInstall then
    Exit;
  { marks a folder whose program was removed but whose data was kept, so it can be used again }
  SaveStringToFile(ExpandConstant('{app}\data\.sensorloom'), '', False);
  if HasParam('/NOSETUP') then
    Exit;
  Args := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\setup.ps1') + '" -SelfContained';
  if WizardIsTaskSelected('rig') then
    Args := Args + ' -Rig';
  if not WizardSilent then
    Args := Args + ' -Pause';
  WizardForm.StatusLabel.Caption := 'Downloading PyTorch, COLMAP and ffmpeg (several GB; progress is in the other window)...';
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Args, ExpandConstant('{app}'), SW_SHOWNORMAL, ewWaitUntilTerminated, Code) or (Code <> 0) then
    SuppressibleMsgBox('The download step did not finish, so not every step is ready yet.' + #13#10 + #13#10 +
      'Run this installer again to continue; what is there already is kept. The Setup tab of the app shows what is missing.', mbError, MB_OK, IDOK);
end;

function InUse(Name: String): Boolean;
var
  F: TFileStream;
  P: String;
begin
  Result := False;
  P := ExpandConstant('{app}\bin\') + Name;
  if FileExists(P) then
  try
    F := TFileStream.Create(P, fmOpenReadWrite);
    F.Free;
  except
    Result := True;
  end;
end;

function InitializeUninstall: Boolean;
begin
  Result := True;
  while Result and (InUse('loom-studio.exe') or InUse('loom-cli.exe')) do
    Result := SuppressibleMsgBox('Sensorloom Studio or a run is still going. Close it, then choose Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
  if not Result then
    Exit;
  DeleteData := HasParam('/DELETEDATA');
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  App: String;
  Names: TArrayOfString;
  I: Integer;
begin
  App := ExpandConstant('{app}');
  if (Step = usUninstall) and not DeleteData then
    DeleteData := SuppressibleMsgBox('Also delete your recordings, splats and own modules?' + #13#10 + #13#10 +
      App + '\data' + #13#10 + App + '\local' + #13#10 + #13#10 + 'This cannot be undone. No keeps them.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES;
  if Step <> usPostUninstall then
    Exit;
  { what setup.ps1 and updates of the app added is not in the uninstaller's own list }
  Names := ['app', 'bin', 'config', 'docs', 'lib', 'modules', 'pipelines', 'rigs', 'scripts', 'tests', 'vendor', 'wheels', '.github', 'venvs', 'tools'];
  for I := 0 to GetArrayLength(Names) - 1 do
    DelTree(App + '\' + Names[I], True, True, True);
  DeleteFile(App + '\VERSION');
  DeleteFile(App + '\setup.ps1');
  if FileExists(App + '.previous\VERSION') then
    DelTree(App + '.previous', True, True, True);
  DelTree(ExpandConstant('{userappdata}\sensorloom'), True, True, True);
  if DeleteData then begin
    DelTree(App + '\data', True, True, True);
    DelTree(App + '\local', True, True, True);
  end;
  RemoveDir(App);
end;
