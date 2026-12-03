(set -e
    # windows
    case "$(uname)" in
    MINGW*)
        # cmd "/C ci.bat"
        exit
        ;;
    esac
    # linux and darwin
    cmake -DFANN_BUILD_TESTS=ON .
    make
    ctest --output-on-failure
)
