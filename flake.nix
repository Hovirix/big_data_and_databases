{
  description = "Telco customer churn analysis";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" "x86_64-darwin" ];
    in {
      devShells = nixpkgs.lib.genAttrs systems (system:
        let pkgs = nixpkgs.legacyPackages.${system};
        in {
          default = pkgs.mkShell {
            packages = [ pkgs.python312 pkgs.uv pkgs.just ];
            env.UV_PYTHON_DOWNLOADS = "never";
            env.LD_LIBRARY_PATH = nixpkgs.lib.optionalString pkgs.stdenv.isLinux (nixpkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ]);
          };
        });
    };
}
