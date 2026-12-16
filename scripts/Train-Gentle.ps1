param([string]$Directory='models/guided', [switch]$Resume, [ValidateRange(1,2147483647)][int]$Steps)
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
 cargo build --release --locked -j 2 -p neuro-trainer
 if ($LASTEXITCODE) {throw 'Trainer build failed.'}
 $arguments = if ($Resume -or (Test-Path -LiteralPath (Join-Path $Directory 'latest.json'))) {
   @('resume','--dir',$Directory)
 } else {
   @('train','--preset','gentle','--config','configs/gentle.json','--dir',$Directory)
 }
 if ($PSBoundParameters.ContainsKey('Steps')) { $arguments += @('--steps',$Steps) }
 & target/release/neuro-trainer @arguments
 exit $LASTEXITCODE
} finally {Pop-Location}
