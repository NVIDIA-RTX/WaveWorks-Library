
# bash script to configure cmake (works w/ cygwin)

cmake_cmd="C:/Program\ Files/CMake/bin/cmake.exe"

cmd="$cmake_cmd
     -G 'Visual Studio 18 2026' -A x64
     .."

echo $cmd
eval $cmd

cmd="$cmake_cmd --build . --config Release -- /v:minimal"
echo $cmd
