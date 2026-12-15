# RasterMoves v0.6.0: repair the two remaining CI regressions if needed, then qualify and publish.
# Windows PowerShell 5.1 or PowerShell 7; requires git and authenticated GitHub CLI.
[CmdletBinding()]
param([string]$PatchPath)
$ErrorActionPreference = 'Stop'
$Repo = 'kieransimkin/RasterMoves'
$Version = '0.6.0'
$Tag = "v$Version"
$VibeVersion = '0.3.0'
# Initialise outside the parameter block for Windows PowerShell 5.1.
if ([string]::IsNullOrWhiteSpace($PatchPath)) {
    $scriptDir = $PSScriptRoot
    if ([string]::IsNullOrWhiteSpace($scriptDir)) { $scriptDir = (Get-Location).Path }
    $PatchPath = Join-Path $scriptDir 'RasterMoves-0.6.0-catalogue-windows-fix-5b17e43.patch'
}
$PatchPath = [IO.Path]::GetFullPath($PatchPath)
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed (exit $LASTEXITCODE)." }
}
function Read-Checked {
    param([string]$Exe, [string[]]$Arguments)
    return ((Invoke-Checked -Exe $Exe -Arguments $Arguments | Out-String).Trim())
}
function Remote-Main {
    $line = Read-Checked git @('ls-remote', '--exit-code', 'origin', 'refs/heads/main')
    return ($line -split '\s+')[0]
}
function Remote-TagCommit {
    $lines = Read-Checked git @('ls-remote', '--tags', 'origin', "refs/tags/$Tag", "refs/tags/${Tag}^{}")
    if (-not $lines) { return $null }
    $direct = $null; $peeled = $null
    foreach ($line in ($lines -split '\r?\n')) {
        $parts = $line -split '\s+', 2
        if ($parts.Count -ne 2) { continue }
        if ($parts[1] -eq "refs/tags/$Tag") { $direct = $parts[0] }
        if ($parts[1] -eq "refs/tags/${Tag}^{}") { $peeled = $parts[0] }
    }
    if ($peeled) { return $peeled }
    if ($direct) { return $direct }
    throw "Cannot interpret remote tag $Tag."
}
function Assert-Jobs {
    param([object[]]$Jobs, [string[]]$Names)
    foreach ($name in $Names) {
        $matches = @($Jobs | Where-Object { $_.name -eq $name })
        if ($matches.Count -ne 1 -or $matches[0].conclusion -ne 'success') { throw "Required job did not pass: $name" }
    }
}
function Wait-ForWorkflow {
    param([string]$Workflow, [string]$Commit, [string]$Ref)
    $run = $null
    $endpoint = "repos/$Repo/actions/workflows/$Workflow/runs?head_sha=$Commit&event=push&per_page=50"
    for ($attempt=0; $attempt -lt 60; $attempt++) {
        $response = (Read-Checked gh @('api', $endpoint)) | ConvertFrom-Json
        $run = $response.workflow_runs | Where-Object { $_.head_sha -eq $Commit -and $_.head_branch -eq $Ref } | Sort-Object created_at -Descending | Select-Object -First 1
        if ($run) { break }
        Start-Sleep -Seconds 5
    }
    if (-not $run) { throw "No $Workflow push run for $Commit ($Ref). Check https://github.com/$Repo/actions" }
    $id = [string]$run.id
    Write-Host "Checking https://github.com/$Repo/actions/runs/$id"
    if ($run.status -ne 'completed') {
        # Do not wait for the caller to guess which run to monitor.
        & gh run watch $id --repo $Repo --exit-status
        # Always inspect actual final state below, including a failed watch.
    }
    $result = (Read-Checked gh @('api', "repos/$Repo/actions/runs/$id")) | ConvertFrom-Json
    if ($result.status -ne 'completed' -or $result.conclusion -ne 'success' -or $result.head_sha -ne $Commit -or $result.head_branch -ne $Ref) {
        throw "Workflow is not green ($($result.status): $($result.conclusion)). No further release actions. Inspect https://github.com/$Repo/actions/runs/$id"
    }
    $response = (Read-Checked gh @('api', "repos/$Repo/actions/runs/$id/jobs?per_page=100&filter=latest")) | ConvertFrom-Json
    if ($Workflow -eq 'tests.yml') {
        Assert-Jobs -Jobs $response.jobs -Names @('unit (ubuntu-latest, 3.10)', 'unit (ubuntu-latest, 3.11)', 'unit (ubuntu-latest, 3.12)', 'unit (ubuntu-latest, 3.13)', 'unit (windows-latest, 3.12)', 'unit (macos-latest, 3.12)', 'runtimes', 'refinement-runtime', 'package', 'gui')
    } else {
        Assert-Jobs -Jobs $response.jobs -Names @('prepare', 'pypi', 'github-release', 'ghcr', 'summary')
        # The release workflow gates these on reusable exact-commit tests and
        # five native installers. GitHub also verifies the full manifest.
        $native = @($response.jobs | Where-Object { $_.name -like 'desktop / *' })
        if ($native.Count -eq 0 -or @($native | Where-Object { $_.conclusion -ne 'success' -and $_.conclusion -ne 'skipped' }).Count -gt 0) { throw 'Native release jobs missing or unsuccessful.' }
    }
}
function Assert-VibeFlow {
    $release = (Read-Checked gh @('api', "repos/kieransimkin/VibeFlow/releases/tags/v$VibeVersion")) | ConvertFrom-Json
    $pkg = Invoke-RestMethod -Uri "https://pypi.org/pypi/danceflow-vibeflow/$VibeVersion/json" -TimeoutSec 30
    if ($release.draft -or $release.prerelease -or $pkg.info.version -ne $VibeVersion) { throw "VibeFlow $VibeVersion is not a verified stable release." }
    foreach ($name in @("danceflow_vibeflow-$VibeVersion-py3-none-any.whl", "danceflow_vibeflow-$VibeVersion.tar.gz")) {
        $a = @($release.assets | Where-Object { $_.name -eq $name -and $_.state -eq 'uploaded' })
        $f = @($pkg.urls | Where-Object { $_.filename -eq $name -and -not $_.yanked })
        if ($a.Count -ne 1 -or $f.Count -ne 1 -or -not $f[0].digests.sha256 -or $a[0].digest -ne ('sha256:' + $f[0].digests.sha256)) { throw "VibeFlow publication mismatch for $name" }
    }
}
function Verify-Release {
    $release = (Read-Checked gh @('api', "repos/$Repo/releases/tags/$Tag")) | ConvertFrom-Json
    if ($release.draft -or $release.prerelease -or $release.tag_name -ne $Tag) { throw 'GitHub release is not public and stable.' }
    $wheel = "rastermoves-$Version-py3-none-any.whl"
    $sdist = "rastermoves-$Version.tar.gz"
    $required = @($wheel, $sdist, 'NATIVE-BUILDS.json', 'SHA256SUMS', "RasterMoves-$Version-Windows-x64-CPU-Setup.exe", "RasterMoves-$Version-Windows-x64-CUDA-Setup.exe", "RasterMoves-$Version-Linux-x86_64-CPU.AppImage", "RasterMoves-$Version-macOS-arm64-CPU.pkg")
    foreach ($name in $required) {
        $assets = @($release.assets | Where-Object { $_.name -eq $name -and $_.state -eq 'uploaded' -and $_.size -gt 0 })
        if ($assets.Count -ne 1) { throw "Missing expected release asset: $name" }
    }
    # Large CUDA AppImages may be split; require the validated assembly metadata.
    $cuda = "RasterMoves-$Version-Linux-x86_64-CUDA.AppImage"
    if (-not ($release.assets | Where-Object { $_.name -eq $cuda -and $_.state -eq 'uploaded' -and $_.size -gt 0 })) {
        foreach ($name in @("$cuda.parts.json", "$cuda.download.sh")) {
            if (-not ($release.assets | Where-Object { $_.name -eq $name -and $_.state -eq 'uploaded' -and $_.size -gt 0 })) { throw "Missing split CUDA asset: $name" }
        }
        if (-not ($release.assets | Where-Object { $_.name -like "$cuda.part*" -and $_.name -match '\.part\d+$' -and $_.state -eq 'uploaded' -and $_.size -gt 0 })) { throw 'Missing CUDA AppImage parts.' }
    }
    foreach ($build in @('Windows-x64-CPU', 'Windows-x64-CUDA', 'Linux-x86_64-CPU', 'Linux-x86_64-CUDA', 'macOS-arm64-CPU')) {
        foreach ($suffix in @('build.json', 'smoke.json')) {
            $name = "RasterMoves-$Version-$build.$suffix"
            if (-not ($release.assets | Where-Object { $_.name -eq $name -and $_.state -eq 'uploaded' -and $_.size -gt 0 })) { throw "Missing native receipt $name" }
        }
    }
    $pkg = $null
    for ($attempt=0; $attempt -lt 12; $attempt++) {
        try { $pkg = Invoke-RestMethod -Uri "https://pypi.org/pypi/rastermoves/$Version/json" -TimeoutSec 15; if ($pkg.info.version -eq $Version) { break } } catch { $pkg = $null }
        Start-Sleep -Seconds 5
    }
    if (-not $pkg -or $pkg.info.version -ne $Version) { throw 'PyPI publication could not be verified. Do not recreate the tag.' }
    if (@($pkg.info.requires_dist | Where-Object { $_ -match '^danceflow[-_]vibeflow\s*==\s*0\.3\.0$' }).Count -ne 1) { throw 'Published wheel does not declare the required VibeFlow pin.' }
    foreach ($name in @($wheel,$sdist)) {
        $a = @($release.assets | Where-Object { $_.name -eq $name })
        $f = @($pkg.urls | Where-Object { $_.filename -eq $name -and -not $_.yanked })
        if ($a.Count -ne 1 -or $f.Count -ne 1 -or -not $f[0].digests.sha256 -or $a[0].digest -ne ('sha256:' + $f[0].digests.sha256)) { throw "PyPI and GitHub artifact hashes do not match: $name" }
    }
    Write-Host "Published and verified RasterMoves $Tag" -ForegroundColor Green
    Write-Host $release.html_url
    Write-Host "https://pypi.org/project/rastermoves/$Version/"
    Write-Host "GHCR publishing job succeeded: ghcr.io/kieransimkin/rastermoves:$Version"
}
function Assert-Source {
    $project = [IO.File]::ReadAllText((Join-Path $root 'pyproject.toml'))
    $module = [IO.File]::ReadAllText((Join-Path $root 'src/rastermoves/__init__.py'))
    if ($project -notmatch '(?m)^name\s*=\s*"rastermoves"\s*$' -or $project -notmatch '(?m)^version\s*=\s*"0\.6\.0"\s*$' -or $module -notmatch '(?m)^__version__\s*=\s*"0\.6\.0"\s*$' -or -not $project.Contains('"danceflow-vibeflow==0.3.0"')) { throw 'RasterMoves version or VibeFlow pin does not match the intended release.' }
    foreach ($path in @('.github/workflows/tests.yml', '.github/workflows/release.yml', '.github/workflows/desktop.yml', 'src/rastermoves/models/2x-realesrgan-x2plus.json', 'src/rastermoves/models/4x-realesrgan-x4plus-anime-6b.json', 'src/rastermoves/models/4x-realesrnet-x4plus.json', 'src/rastermoves/models/4x-realesr-general-wdn-x4v3.json')) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required source missing: $path" }
        Invoke-Checked git @('ls-files','--error-unmatch','--',$path) | Out-Null
    }
}
Get-Command git, gh -ErrorAction Stop | Out-Null
Invoke-Checked gh @('auth','status','--hostname','github.com')
$root = Read-Checked git @('rev-parse','--show-toplevel')
Push-Location -LiteralPath $root
try {
    $remote = Read-Checked git @('remote','get-url','origin')
    if ($remote -notmatch '^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)kieransimkin/RasterMoves(\.git)?/?$') { throw "Wrong repository: $remote" }
    if ((Read-Checked git @('branch','--show-current')) -ne 'main') { throw 'Switch to main before releasing.' }
    if (Read-Checked git @('status','--porcelain','--untracked-files=no')) { throw 'Commit or stash tracked changes first; the release script will not overwrite them.' }
    # Resume existing immutable tags; never move or delete them.
    $existing = Remote-TagCommit
    if ($existing) { Write-Host "$Tag already exists at $existing. Resuming release verification only."; Wait-ForWorkflow -Workflow 'release.yml' -Commit $existing -Ref $Tag; Verify-Release; return }
    Assert-VibeFlow
    Invoke-Checked git @('pull','--ff-only','origin','main')
    $commit = Read-Checked git @('rev-parse','HEAD')
    if ($commit -ne (Remote-Main)) { throw 'Local main differs from remote main; push/review your changes explicitly first.' }
    Assert-Source
    $duplicate = 'src/rastermoves/models/4x-realesr-animevideov3.json'
    $fixedBlobs = [ordered]@{
        'src/rastermoves/lora.py' = '552fe866e79fb4957f4336d5f6f022764c0a88a0'
        'tests/test_lora.py' = 'cf8728f17b78129fe635f9a33f031f5bb1f33c0c'
        'tests/test_restoration.py' = '08e33186d8b729191f0debe5e01da3799249c130'
        'src/rastermoves/models/4x-realesr-animevideo-v3.json' = '1d0f6ed6e3ead743b2d3b1bb755fbeb5f920de7a'
    }
    $alreadyFixed = -not (Read-Checked git @('ls-files','--',$duplicate))
    foreach ($path in $fixedBlobs.Keys) {
        $blob = Read-Checked git @('rev-parse', "${commit}:$path")
        if ($blob -ne $fixedBlobs[$path]) { $alreadyFixed = $false }
    }
    $needsPush = $false
    if (-not $alreadyFixed) {
        $before = [ordered]@{
            'src/rastermoves/lora.py' = 'e06a471d9426e843eed9668b5b6131c3bf329570'
            'tests/test_lora.py' = '09db09f58cedc83de5205595f488f277c2fe6379'
            'tests/test_restoration.py' = '08e33186d8b729191f0debe5e01da3799249c130'
            'src/rastermoves/models/4x-realesr-animevideo-v3.json' = '1d0f6ed6e3ead743b2d3b1bb755fbeb5f920de7a'
            'src/rastermoves/models/4x-realesr-animevideov3.json' = '0a02fad1a97742db8d008d240efac063627a9023'
            'CHANGELOG.md' = '3b1ca03142f4795b4bd94b919f3d8f68f15bf9a4'
        }
        foreach ($path in $before.Keys) {
            if ((Read-Checked git @('rev-parse', "${commit}:$path")) -ne $before[$path]) { throw "Source changed at $path; review the patch against current main before applying." }
        }
        if (-not (Test-Path -LiteralPath $PatchPath -PathType Leaf)) { throw "Download the new fix patch beside this script: $PatchPath" }
        if ((Get-FileHash -LiteralPath $PatchPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne '99b5433eae3fed31beec609546a63db9517770a5d6d27a6f81732982b6a67242') { throw 'Patch checksum differs from the reviewed patch. Download it again.' }
        Invoke-Checked git @('apply','--check','--index','--',$PatchPath)
        Invoke-Checked git @('apply','--index','--',$PatchPath)
        Invoke-Checked git @('diff','--cached','--check')
        Invoke-Checked git @('commit','-m','Fix duplicate AnimeVideo manifest and Windows LoRA identity')
        $commit = Read-Checked git @('rev-parse','HEAD')
        $needsPush = $true
    } else {
        Write-Host 'CI fixes already committed; no patch file needed.' -ForegroundColor Green
    }
    foreach ($path in $fixedBlobs.Keys) {
        if ((Read-Checked git @('rev-parse', "${commit}:$path")) -ne $fixedBlobs[$path]) { throw "Expected fixed blob not present: $path" }
    }
    if ((Read-Checked git @('ls-files','--',$duplicate)) -or (Test-Path -LiteralPath $duplicate)) { throw "Duplicate manifest still exists: $duplicate. Review it and remove or move the unpinned duplicate outside the package before release." }
    # Check both the committed catalogue and the working tree for accidental
    # additions from previously ignored local model definitions.
    $expected = @('2x-NomosUni-span-multijpg.json','2x-realesrgan-x2plus.json','4x-LexicaHAT.json','4x-Remacri.json','4x-SPANkendata.json','4x-UltraSharpV2.json','4x-realesr-animevideo-v3.json','4x-realesr-general-wdn-x4v3.json','4x-realesr-general-x4v3.json','4x-realesrgan-x4plus.json','4x-realesrgan-x4plus-anime-6b.json','4x-realesrnet-x4plus.json')
    $actual = @(Get-ChildItem -LiteralPath 'src/rastermoves/models' -Filter '*.json' -File | ForEach-Object { $_.Name })
    if ($actual.Count -ne $expected.Count -or @(Compare-Object -ReferenceObject $expected -DifferenceObject $actual -CaseSensitive).Count -gt 0) { throw 'Working-tree model manifest inventory is not the intended twelve-model catalogue.' }
    foreach ($name in $expected) {
        Invoke-Checked git @('ls-files','--error-unmatch','--',"src/rastermoves/models/$name") | Out-Null
    }
    Assert-Source
    if (Read-Checked git @('status','--porcelain','--untracked-files=no')) { throw 'Tracked files changed; review before pushing or tagging.' }
    if ($needsPush) { Invoke-Checked git @('push','origin','HEAD:refs/heads/main') }
    Write-Host "Fixes and twelve-model catalogue verified in $commit." -ForegroundColor Green
    if ($commit -ne (Remote-Main)) { throw 'main changed before qualification.' }
    Wait-ForWorkflow -Workflow 'tests.yml' -Commit $commit -Ref 'main'
    if ($commit -ne (Remote-Main) -or $commit -ne (Read-Checked git @('rev-parse','HEAD')) -or (Read-Checked git @('status','--porcelain','--untracked-files=no'))) { throw 'main or working tree changed during qualification; refusing to tag.' }
    $existing = Remote-TagCommit
    if ($existing) {
        if ($existing -ne $commit) { throw "$Tag appeared at another commit. Refusing to alter it." }
    } else {
        # Fail closed if this version was already published but its tag is missing.
        $published = $null
        try { $published = Invoke-RestMethod -Uri "https://pypi.org/pypi/rastermoves/$Version/json" -TimeoutSec 20 } catch {
            if (-not $_.Exception.Response -or [int]$_.Exception.Response.StatusCode -ne 404) { throw }
        }
        if ($published) { throw "$Version already exists on PyPI. Investigate before tagging." }
        if (Read-Checked git @('tag','--list',$Tag)) {
            if ((Read-Checked git @('rev-parse',"refs/tags/${Tag}^{commit}")) -ne $commit) { throw 'Local version tag refers to another commit; refusing to move it.' }
        } else { Invoke-Checked git @('tag','-a',$Tag,$commit,'-m',"RasterMoves $Tag - VibeFlow 0.3.0 and expanded restoration catalogue") }
        Invoke-Checked git @('push','origin',"refs/tags/$Tag")
    }
    if ((Remote-TagCommit) -ne $commit) { throw 'Remote tag is not the qualified commit.' }
    Wait-ForWorkflow -Workflow 'release.yml' -Commit $commit -Ref $Tag
    Verify-Release
} finally { Pop-Location }
