# Run by pixi on activation (see [activation] in pixi.toml).
# Append the Ames Stereo Pipeline bin/ to PATH when ASP_HOME points at an ASP install.
# Appended, never prepended: ASP ships its own gdal*/python and must not shadow this environment.
if [ -n "${ASP_HOME:-}" ] && [ -d "${ASP_HOME}/bin" ]; then
    case ":${PATH}:" in
        *":${ASP_HOME}/bin:"*) ;;
        *) export PATH="${PATH}:${ASP_HOME}/bin" ;;
    esac
fi
