param([string]$Serial)
$ErrorActionPreference='Stop'
$devices = @(adb devices -l)
$devices | Write-Host
$authorized = @($devices | Where-Object { $_ -match '^\S+\s+device\s' } | ForEach-Object { ($_ -split '\s+')[0] })
if (!$Serial) {
 if ($authorized.Count -ne 1) { throw 'Connect one authorized physical phone or specify -Serial.' }
 $Serial=$authorized[0]
}
if ($authorized -notcontains $Serial) { throw 'Selected phone is not authorized.' }
$qemu=(adb -s $Serial shell getprop ro.kernel.qemu)
if ($Serial -like 'emulator-*' -or "$qemu".Trim() -eq '1') { throw 'Select a physical phone.' }
adb -s $Serial shell wm size
adb -s $Serial shell wm density
adb -s $Serial shell dumpsys display | Select-String 'DisplayInfo|rotation|appWidth|appHeight'
