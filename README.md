git rev-list --objects origin/main..HEAD |
  git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' |
  Where-Object { $_ -match '^blob ' } |
  Sort-Object { [long](($_ -split ' ')[2]) } -Descending |
  Select-Object -First 20# DACN
DACN
