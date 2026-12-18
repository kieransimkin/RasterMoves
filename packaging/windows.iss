#ifndef AppVersion
  #error AppVersion is required
#endif
#ifndef Edition
  #error Edition is required
#endif
#ifndef SpanData
  #define SpanData "no"
#endif
[Setup]
AppId=RasterMoves-{#Edition}
AppName=RasterMoves ({#Edition})
AppVersion={#AppVersion}
AppPublisher=Kieran Simkin
AppPublisherURL=https://kieransimkin.co.uk/danceflow/rastermoves/
AppSupportURL=https://github.com/kieransimkin/RasterMoves/issues
DefaultDirName={localappdata}\Programs\RasterMoves\{#Edition}
DefaultGroupName=RasterMoves ({#Edition})
PrivilegesRequired=lowest
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDirectory}
OutputBaseFilename=RasterMoves-{#AppVersion}-Windows-x64-{#Edition}-Setup
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\RasterMoves.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
LicenseFile={#LicenseFile}
#if (Edition == "CUDA") || (SpanData == "yes")
DiskSpanning=yes
DiskSliceSize=1500000000
SlicesPerDisk=1
#endif
[Files]
Source: "{#BundleDirectory}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\RasterMoves ({#Edition})"; Filename: "{app}\RasterMoves.exe"
[Run]
Filename: "{app}\RasterMoves.exe"; Description: "Open RasterMoves"; Flags: nowait postinstall skipifsilent
