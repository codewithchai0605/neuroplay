Get-Command cargo,rustc,rustup,adb,java,ffprobe,ffmpeg,gradle,cargo-ndk -ErrorAction Continue | Select-Object Name,Source
rustup show
java -version
Get-ChildItem "$env:ANDROID_HOME/ndk","$env:ANDROID_HOME/platforms" | Select-Object Name
adb devices -l
