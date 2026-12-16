param([string]$Gradle,[string]$Serial,[switch]$Offline,[switch]$DirectLink,
      [switch]$Release,[string]$Policy)
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
 if ($Policy -and !$Release) { throw 'Use -Release when selecting a bundled policy.' }
 if ($Release -and $Serial) { throw 'Sign the release APK before installing it.' }
 if (!$env:ANDROID_HOME) { $env:ANDROID_HOME=$env:ANDROID_SDK_ROOT }
 if (!$Gradle) {
  $installed = Get-ChildItem "$env:USERPROFILE/.gradle/wrapper/dists/gradle-8.9-bin" -Filter gradle.bat -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
  $Gradle = if ($installed) { $installed.FullName } else { 'gradle' }
 }
 if (!$env:ANDROID_NDK_HOME) { $env:ANDROID_NDK_HOME="$env:ANDROID_HOME\ndk\28.2.13676358" }
 $cargoFlags=@('--locked','--release','-j','2','-p','neuro-android')
 $gradleFlags=@('--no-daemon','--max-workers=2','-p','android',':app:assembleDebug',':app:testDebugUnitTest')
 if ($Release) {
  $gradleFlags=@('--no-daemon','--max-workers=2','-p','android',':app:assembleRelease',':app:testReleaseUnitTest')
  if ($Policy) {
   $selectedPolicy=(Resolve-Path -LiteralPath $Policy).Path
   $verifyFlags=@('run','--release','--locked','-j','2','-p','neuro-trainer')
   if ($Offline) { $verifyFlags+='--offline' }
   cargo @verifyFlags -- verify-phone-policy $selectedPolicy
   if ($LASTEXITCODE) { throw 'Policy validation failed.' }
   $gradleFlags += "-PneuroReleasePolicy=$selectedPolicy"
  }
 }
 if ($Offline) { $cargoFlags+='--offline'; $gradleFlags+='--offline' }
 if ($DirectLink) {
  $toolchain=(rustc --print sysroot)
  $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$toolchain\lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe"
  $base="$env:ANDROID_NDK_HOME\toolchains\llvm\prebuilt\windows-x86_64"
  $lib="$base\sysroot\usr\lib\aarch64-linux-android"
  $env:RUSTFLAGS="-C linker-flavor=ld.lld -L native=$lib\30 -L native=$lib -L native=$base\lib\clang\19\lib\linux\aarch64 -C link-arg=-z -C link-arg=max-page-size=16384"
  cargo build --target aarch64-linux-android @cargoFlags
  if ($LASTEXITCODE) { throw 'Native link failed.' }
  New-Item -Force -Type Directory android/app/src/main/jniLibs/arm64-v8a | Out-Null
  Copy-Item target/aarch64-linux-android/release/libneuro_android.so android/app/src/main/jniLibs/arm64-v8a/
 } else {
  cargo ndk -p 30 -t arm64-v8a -o android/app/src/main/jniLibs build @cargoFlags
  if ($LASTEXITCODE) { throw 'NDK build failed.' }
 }
 & $Gradle @gradleFlags
 if ($LASTEXITCODE) { throw 'APK assembly failed.' }
 $apk=if ($Release) { (Resolve-Path android/app/build/outputs/apk/release/app-release-unsigned.apk).Path } else { (Resolve-Path android/app/build/outputs/apk/debug/app-debug.apk).Path }
 if ($Release -and $Policy) {
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive=[IO.Compression.ZipFile]::OpenRead($apk)
  $sha=[Security.Cryptography.SHA256]::Create()
  try {
   $stream=$archive.GetEntry('assets/practice-policy.json').Open()
   try { $embedded=[Convert]::ToBase64String($sha.ComputeHash($stream)) }
   finally { $stream.Dispose() }
   $expected=[Convert]::ToBase64String($sha.ComputeHash([IO.File]::ReadAllBytes($selectedPolicy)))
  } finally { $archive.Dispose(); $sha.Dispose() }
  if ($embedded -cne $expected) {
   throw 'Packaged policy differs from the requested export.'
  }
 }
 Write-Host $apk
 if ($Serial) { & "$PSScriptRoot/Device.ps1" -Serial $Serial; adb -s $Serial install $apk; if ($LASTEXITCODE) {throw 'Install failed.'} }
} finally { Pop-Location }
